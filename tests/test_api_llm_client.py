"""Unit tests for LocalLLMClient dual-engine implementation (Ollama & vLLM/OpenAI)."""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from agent.llm import AgentLLM
from api.llm_client import LocalLLMClient


@pytest.mark.asyncio
async def test_ollama_chat_completion_success():
    """Verify non-streaming chat completion with Ollama returns normalized dictionary."""
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "model": "deepsearch-3b:latest",
        "created_at": "2026-11-20T12:00:00Z",
        "message": {"role": "assistant", "content": "Analysis of quantum systems."},
        "done": True,
        "prompt_eval_count": 25,
        "eval_count": 10,
    }

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value = mock_response

        client = LocalLLMClient(provider="ollama", base_url="http://localhost:11434")
        result = await client.chat_completion(
            messages=[{"role": "user", "content": "Explain quantum systems"}],
            temperature=0.2,
            max_tokens=1500,
        )

        assert mock_post.called
        call_url = mock_post.call_args[0][0]
        assert call_url == "http://localhost:11434/api/chat"

        call_json = mock_post.call_args[1]["json"]
        assert call_json["model"] == "deepsearch-3b:latest"
        assert call_json["stream"] is False
        assert call_json["options"]["num_predict"] == 1500
        assert "<|im_end|>" in call_json["options"]["stop"]

        # Check normalization
        assert result["choices"][0]["message"]["content"] == "Analysis of quantum systems."
        assert result["usage"]["total_tokens"] == 35


@pytest.mark.asyncio
async def test_ollama_stream_chat_completion_success():
    """Verify streaming token generation with Ollama NDJSON chunks."""
    ndjson_lines = [
        json.dumps({"message": {"content": "Quantum "}, "done": False}),
        json.dumps({"message": {"content": "computing "}, "done": False}),
        json.dumps({"message": {"content": "overview."}, "done": True}),
    ]

    async def mock_aiter_lines():
        for line in ndjson_lines:
            yield line

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.aiter_lines = mock_aiter_lines
    mock_resp.raise_for_status = MagicMock()

    mock_stream_ctx = MagicMock()
    mock_stream_ctx.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_stream_ctx.__aexit__ = AsyncMock(return_value=None)

    with patch("httpx.AsyncClient.stream", return_value=mock_stream_ctx):
        client = LocalLLMClient(provider="ollama", base_url="http://localhost:11434")
        tokens = []
        async for token in client.stream_chat_completion(
            messages=[{"role": "user", "content": "Explain quantum computing"}]
        ):
            tokens.append(token)

        assert tokens == ["Quantum ", "computing ", "overview."]


@pytest.mark.asyncio
async def test_openai_chat_completion_success():
    """Verify OpenAI/vLLM completion calls standard endpoint with auth header."""
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "id": "chatcmpl-test",
        "model": "deepsearch-3b",
        "choices": [{"message": {"role": "assistant", "content": "OpenAI format result."}}],
    }

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value = mock_response

        client = LocalLLMClient(
            provider="vllm",
            base_url="http://localhost:8000/v1",
            api_key="sk-testkey",
        )
        result = await client.chat_completion(
            messages=[{"role": "user", "content": "Hello"}]
        )

        assert mock_post.called
        call_url = mock_post.call_args[0][0]
        assert call_url == "http://localhost:8000/v1/chat/completions"

        call_headers = mock_post.call_args[1]["headers"]
        assert call_headers["Authorization"] == "Bearer sk-testkey"
        assert result["choices"][0]["message"]["content"] == "OpenAI format result."


@pytest.mark.asyncio
async def test_openai_stream_chat_completion_success():
    """Verify OpenAI/vLLM SSE line parsing delta content."""
    sse_lines = [
        'data: {"choices": [{"delta": {"content": "Token "}}]}',
        'data: {"choices": [{"delta": {"content": "Stream."}}]}',
        "data: [DONE]",
    ]

    async def mock_aiter_lines():
        for line in sse_lines:
            yield line

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.aiter_lines = mock_aiter_lines
    mock_resp.raise_for_status = MagicMock()

    mock_stream_ctx = MagicMock()
    mock_stream_ctx.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_stream_ctx.__aexit__ = AsyncMock(return_value=None)

    with patch("httpx.AsyncClient.stream", return_value=mock_stream_ctx):
        client = LocalLLMClient(provider="openai", base_url="http://localhost:8000/v1")
        tokens = []
        async for token in client.stream_chat_completion(
            messages=[{"role": "user", "content": "Hello"}]
        ):
            tokens.append(token)

        assert tokens == ["Token ", "Stream."]


@pytest.mark.asyncio
async def test_llm_client_http_error_raised():
    """Verify HTTP status errors are properly raised on server failure."""
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 500
    mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
        "500 Internal Server Error",
        request=MagicMock(),
        response=mock_response,
    )

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value = mock_response
        client = LocalLLMClient(provider="ollama")

        with pytest.raises(httpx.HTTPStatusError):
            await client.chat_completion(messages=[{"role": "user", "content": "Test"}])


@pytest.mark.asyncio
async def test_agent_llm_qwen35_disables_thinking_and_uses_ollama_timeout():
    """Verify AgentLLM disables thinking for qwen3.5 models and defaults Ollama timeout to 120s."""
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "message": {"role": "assistant", "content": '{"outline": [], "search_queries": []}'},
        "done": True,
    }

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value = mock_response

        qwen35 = AgentLLM(model="qwen3.5:4b", provider="ollama")
        assert qwen35.timeout == 120.0
        await qwen35.agenerate([{"role": "user", "content": "Plan"}], max_tokens=1000)
        assert mock_post.call_args[1]["json"]["think"] is False

        mock_post.reset_mock()
        qwen25 = AgentLLM(model="qwen2.5:3b", provider="ollama")
        await qwen25.agenerate([{"role": "user", "content": "Plan"}], max_tokens=1000)
        assert "think" not in mock_post.call_args[1]["json"]
