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

from telemetry.spans import llm_span, record_llm_result

logger = logging.getLogger(__name__)

VALID_THINKING_LEVELS = ("off", "low", "medium", "high")
_KNOWN_THINKING_MODEL_PREFIXES = (
    "qwen3",
    "deepseek-r1",
    "qwq",
    "gpt-oss",
    "openai-gpt-oss",
    "cogito",
    "o1",
    "o3",
    "o4",
    "gpt-5",
    "gemini-2.5",
)


def _normalize_thinking_level(value: str | None) -> str | None:
    """Normalize a thinking/reasoning level string to off|low|medium|high, or None if invalid."""
    if not value:
        return None
    normalized = value.strip().lower()
    if normalized in ("off", "none", "false", "0", "no"):
        return "off"
    if normalized in ("low", "medium", "high"):
        return normalized
    if normalized in ("true", "1", "yes", "on"):
        return "medium"
    return None


def resolve_thinking_level(
    explicit: str | None = None,
    *,
    provider: str = "",
    model: str = "",
) -> str:
    """Resolve effective thinking level from explicit override, THINKING_LEVEL env, or legacy env vars."""
    parsed = _normalize_thinking_level(explicit)
    if parsed is not None:
        return parsed

    env_level = _normalize_thinking_level(os.getenv("THINKING_LEVEL"))
    if env_level is not None:
        return env_level

    normalized_provider = provider.strip().lower()
    if normalized_provider == "ollama" and os.getenv("OLLAMA_DISABLE_THINKING") is not None:
        disable = os.getenv("OLLAMA_DISABLE_THINKING", "true").strip().lower()
        return "medium" if disable in ("false", "0", "no") else "off"

    if normalized_provider != "ollama" and os.getenv("OPENAI_REASONING_EFFORT") is not None:
        legacy = _normalize_thinking_level(os.getenv("OPENAI_REASONING_EFFORT"))
        if legacy is not None:
            return legacy

    if normalized_provider != "ollama" and model.lower().startswith(("gpt-oss", "openai-gpt-oss")):
        return "low"

    return "off"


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

    async def get_context_length(self) -> int | None:
        """Return the model's effective context window in tokens, or None if unknown."""
        return None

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

    _MAX_OLLAMA_NUM_CTX = 32768
    _context_length_cache: dict[tuple[str, str], int] = {}
    _ollama_capabilities_cache: dict[tuple[str, str], set[str] | None] = {}
    _openai_unsupported_reasoning_cache: set[tuple[str, str]] = set()

    def __init__(
        self,
        model: str = "deepsearch-3b:latest",
        provider: str = "ollama",
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float | None = None,
        token_callback: Callable[[str], Any] | None = None,
        thinking_level: str | None = None,
    ) -> None:
        self.model = model
        self.provider = provider.lower()
        self.api_key = api_key or ""
        self._thinking_level_explicit = _normalize_thinking_level(thinking_level) is not None or (
            _normalize_thinking_level(os.getenv("THINKING_LEVEL")) is not None
        )
        self.thinking_level = resolve_thinking_level(
            thinking_level,
            provider=self.provider,
            model=self.model,
        )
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

    @staticmethod
    def _parse_ollama_context_length(show_payload: dict[str, Any]) -> int | None:
        """Extract effective context window from an Ollama /api/show response."""
        parameters = show_payload.get("parameters")
        if isinstance(parameters, str):
            match = re.search(r"(?m)^\s*num_ctx\s+(\d+)\b", parameters)
            if match:
                val = int(match.group(1))
                if val > 0:
                    return val

        model_info = show_payload.get("model_info")
        if isinstance(model_info, dict):
            for key, value in model_info.items():
                if isinstance(key, str) and key.endswith(".context_length") and isinstance(value, int) and value > 0:
                    return value

        return None

    @staticmethod
    def _parse_ollama_capabilities(show_payload: dict[str, Any]) -> set[str] | None:
        """Extract normalized capability strings from an Ollama /api/show response."""
        capabilities = show_payload.get("capabilities")
        if isinstance(capabilities, list):
            return {str(item).strip().lower() for item in capabilities if item}
        return None

    async def _fetch_ollama_show(self) -> dict[str, Any] | None:
        """Query Ollama /api/show and update context-length and capability caches."""
        if self.provider != "ollama":
            return None

        cache_key = (self.base_url, self.model)
        url = f"{self.base_url}/api/show"
        try:
            async with httpx.AsyncClient(timeout=min(self.timeout, 5.0)) as client:
                response = await client.post(url, json={"model": self.model})
                response.raise_for_status()
                data = response.json()
            if isinstance(data, dict):
                ctx_len = self._parse_ollama_context_length(data)
                if ctx_len is not None:
                    self._context_length_cache[cache_key] = ctx_len
                caps = self._parse_ollama_capabilities(data)
                self._ollama_capabilities_cache[cache_key] = caps
                return data
        except Exception as e:  # noqa: BLE001
            logger.debug("Failed to query Ollama /api/show for '%s': %s", self.model, e)
        return None

    async def get_context_length(self) -> int | None:
        """Query Ollama /api/show for the model's effective context window in tokens."""
        if self.provider != "ollama":
            return None

        cache_key = (self.base_url, self.model)
        if cache_key in self._context_length_cache:
            return self._context_length_cache[cache_key]

        await self._fetch_ollama_show()
        return self._context_length_cache.get(cache_key)

    async def _supports_ollama_thinking(self) -> bool | None:
        """Return True/False if Ollama /api/show reports thinking capability, or None if unknown."""
        if self.provider != "ollama":
            return None

        cache_key = (self.base_url, self.model)
        if cache_key not in self._ollama_capabilities_cache:
            await self._fetch_ollama_show()

        caps = self._ollama_capabilities_cache.get(cache_key)
        if caps is not None:
            return "thinking" in caps
        return None

    async def agenerate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 1500,
    ) -> str:
        """Query LLM endpoint asynchronously."""
        invocation_params = {
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": self.token_callback is not None,
        }
        with llm_span(
            model_name=self.model,
            provider=self.provider,
            messages=messages,
            invocation_params=invocation_params,
        ) as span:
            output_text = ""
            prompt_tokens: int | None = None
            completion_tokens: int | None = None
            total_tokens: int | None = None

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
                    cached_ctx = self._context_length_cache.get((self.base_url, self.model))
                    if cached_ctx and cached_ctx > 4096:
                        payload["options"]["num_ctx"] = min(cached_ctx, self._MAX_OLLAMA_NUM_CTX)

                    supports_thinking = await self._supports_ollama_thinking()
                    if supports_thinking is None:
                        supports_thinking = self.model.lower().startswith(_KNOWN_THINKING_MODEL_PREFIXES)
                    if supports_thinking:
                        if self.thinking_level == "off":
                            payload["think"] = False
                        elif self.model.lower().startswith(("gpt-oss", "openai-gpt-oss")):
                            payload["think"] = self.thinking_level
                        else:
                            payload["think"] = True
                    headers = {"Content-Type": "application/json"}

                    if not stream:
                        response = await client.post(url, json=payload, headers=headers)
                        if response.status_code == 400 and "think" in payload:
                            payload = {k: v for k, v in payload.items() if k != "think"}
                            self._ollama_capabilities_cache[(self.base_url, self.model)] = set()
                            response = await client.post(url, json=payload, headers=headers)
                        response.raise_for_status()
                        data = response.json()
                        output_text = data.get("message", {}).get("content") or ""
                        prompt_tokens = data.get("prompt_eval_count")
                        completion_tokens = data.get("eval_count")
                    else:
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
                                    if chunk.get("prompt_eval_count") is not None:
                                        prompt_tokens = chunk.get("prompt_eval_count")
                                    if chunk.get("eval_count") is not None:
                                        completion_tokens = chunk.get("eval_count")
                                    break
                        output_text = "".join(accumulated)

                elif self.provider == "anthropic":
                    url = _resolve_anthropic_messages_url(self.base_url)
                    stream = self.token_callback is not None
                    system_parts = [m["content"] for m in messages if m.get("role") == "system" and m.get("content")]
                    chat_messages = [
                        {"role": m["role"], "content": m["content"]}
                        for m in messages
                        if m.get("role") != "system"
                    ]
                    payload = {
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
                        usage = data.get("usage") or {}
                        prompt_tokens = usage.get("input_tokens")
                        completion_tokens = usage.get("output_tokens")
                        output_text = "".join(
                            block.get("text", "")
                            for block in data.get("content", [])
                            if block.get("type") == "text"
                        )
                    else:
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
                                chunk_type = chunk.get("type")
                                if chunk_type == "message_start":
                                    usage = (chunk.get("message") or {}).get("usage") or {}
                                    if usage.get("input_tokens") is not None:
                                        prompt_tokens = usage.get("input_tokens")
                                elif chunk_type == "message_delta":
                                    usage = chunk.get("usage") or {}
                                    if usage.get("output_tokens") is not None:
                                        completion_tokens = usage.get("output_tokens")
                                elif chunk_type == "content_block_delta":
                                    delta = chunk.get("delta", {})
                                    if delta.get("type") == "text_delta":
                                        token = delta.get("text", "")
                                        if token:
                                            accumulated.append(token)
                                            if self.token_callback:
                                                await _invoke_token_callback(self.token_callback, token)
                        output_text = "".join(accumulated)

                else:
                    # OpenAI-compatible (/v1/chat/completions)
                    url = _resolve_openai_chat_url(self.base_url)

                    resolved_max_tokens = max_tokens
                    is_gpt_oss = self.model.lower().startswith(("gpt-oss", "openai-gpt-oss"))
                    is_known_reasoning = self.model.lower().startswith(_KNOWN_THINKING_MODEL_PREFIXES)
                    if is_gpt_oss or self.thinking_level != "off":
                        resolved_max_tokens = max(max_tokens, 3000)

                    stream = self.token_callback is not None
                    payload = {
                        "model": self.model,
                        "messages": messages,
                        "temperature": temperature,
                        "max_tokens": resolved_max_tokens,
                        "stream": stream,
                        "stop": ["<|im_end|>", "<|endoftext|>"],
                    }
                    cache_key = (self.base_url, self.model)
                    if cache_key not in self._openai_unsupported_reasoning_cache:
                        if self.thinking_level != "off":
                            payload["reasoning_effort"] = self.thinking_level
                        elif is_gpt_oss or (self._thinking_level_explicit and is_known_reasoning):
                            payload["reasoning_effort"] = "none" if not is_gpt_oss else "low"
                    if stream:
                        payload["stream_options"] = {"include_usage": True}
                    headers = {"Content-Type": "application/json"}
                    if self.api_key:
                        headers["Authorization"] = f"Bearer {self.api_key}"

                    if not stream:
                        response = await client.post(url, json=payload, headers=headers)
                        if response.status_code == 400 and "reasoning_effort" in payload:
                            payload = {
                                k: v for k, v in payload.items() if k != "reasoning_effort"
                            }
                            self._openai_unsupported_reasoning_cache.add(cache_key)
                            response = await client.post(url, json=payload, headers=headers)
                        response.raise_for_status()
                        data = response.json()
                        usage = data.get("usage") or {}
                        prompt_tokens = usage.get("prompt_tokens")
                        completion_tokens = usage.get("completion_tokens")
                        total_tokens = usage.get("total_tokens")
                        output_text = data["choices"][0]["message"].get("content") or ""
                    else:
                        accumulated = []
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
                                    usage = chunk.get("usage") or {}
                                    if usage:
                                        if usage.get("prompt_tokens") is not None:
                                            prompt_tokens = usage.get("prompt_tokens")
                                        if usage.get("completion_tokens") is not None:
                                            completion_tokens = usage.get("completion_tokens")
                                        if usage.get("total_tokens") is not None:
                                            total_tokens = usage.get("total_tokens")
                                    choices = chunk.get("choices", [])
                                    if choices:
                                        delta = choices[0].get("delta", {})
                                        token = delta.get("content", "")
                                        if token:
                                            accumulated.append(token)
                                            if self.token_callback:
                                                await _invoke_token_callback(self.token_callback, token)
                        output_text = "".join(accumulated)

            record_llm_result(
                span,
                output_text=output_text,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
            )
            return output_text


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
