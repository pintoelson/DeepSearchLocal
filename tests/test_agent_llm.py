"""Unit tests for agent LLM client and structured output parser."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent.llm import AgentLLM, MockAgentLLM, StructuredOutputParser


def test_structured_output_parser_direct_json():
    raw = '{"outline": ["A", "B"], "search_queries": ["Q1"]}'
    res = StructuredOutputParser.extract_json(raw)
    assert res["outline"] == ["A", "B"]
    assert res["search_queries"] == ["Q1"]


def test_structured_output_parser_markdown_fence():
    raw = """Here is the research plan:
```json
{
  "outline": ["Sec 1", "Sec 2"],
  "search_queries": ["Q1", "Q2"]
}
```
Hope this helps!"""
    res = StructuredOutputParser.extract_json(raw)
    assert res["outline"] == ["Sec 1", "Sec 2"]
    assert res["search_queries"] == ["Q1", "Q2"]


def test_structured_output_parser_trailing_comma():
    raw = """{
      "outline": ["Sec 1", "Sec 2",],
      "search_queries": ["Q1",],
    }"""
    res = StructuredOutputParser.extract_json(raw)
    assert res["outline"] == ["Sec 1", "Sec 2"]


def test_structured_output_parser_invalid():
    with pytest.raises(ValueError):
        StructuredOutputParser.extract_json("Not a json at all")


@pytest.mark.asyncio
async def test_mock_agent_llm():
    mock_llm = MockAgentLLM(default_response='{"status": "ok"}')
    messages = [{"role": "user", "content": "Hello"}]
    res = await mock_llm.agenerate(messages)
    assert res == '{"status": "ok"}'
    assert len(mock_llm.call_history) == 1
    assert mock_llm.call_history[0] == messages


@pytest.mark.asyncio
async def test_agent_llm_get_context_length_prefers_modelfile_num_ctx_and_caches():
    AgentLLM._context_length_cache.clear()
    llm = AgentLLM(model="custom-8b:latest", provider="ollama", base_url="http://localhost:11434")

    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.json.return_value = {
        "parameters": "temperature 0.2\nnum_ctx 8192\n",
        "model_info": {"llama.context_length": 131072},
    }

    mock_client = AsyncMock()
    mock_client.post.return_value = mock_response
    mock_client.__aenter__.return_value = mock_client
    mock_client.__aexit__.return_value = False

    with patch("agent.llm.httpx.AsyncClient", return_value=mock_client):
        ctx_first = await llm.get_context_length()
        ctx_second = await llm.get_context_length()

    assert ctx_first == 8192
    assert ctx_second == 8192
    assert mock_client.post.call_count == 1
    AgentLLM._context_length_cache.clear()


@pytest.mark.asyncio
async def test_agent_llm_get_context_length_falls_back_to_model_info_and_sets_num_ctx():
    AgentLLM._context_length_cache.clear()
    llm = AgentLLM(model="qwen2.5:14b", provider="ollama", base_url="http://localhost:11434")

    show_response = MagicMock()
    show_response.raise_for_status = MagicMock()
    show_response.json.return_value = {
        "parameters": "temperature 0.2\n",
        "model_info": {"qwen2.context_length": 32768},
    }
    chat_response = MagicMock()
    chat_response.raise_for_status = MagicMock()
    chat_response.json.return_value = {"message": {"content": "ok"}}

    mock_client = AsyncMock()
    mock_client.post.side_effect = [show_response, chat_response]
    mock_client.__aenter__.return_value = mock_client
    mock_client.__aexit__.return_value = False

    with patch("agent.llm.httpx.AsyncClient", return_value=mock_client):
        ctx_len = await llm.get_context_length()
        await llm.agenerate([{"role": "user", "content": "hi"}])

    assert ctx_len == 32768
    chat_call_payload = mock_client.post.call_args_list[1].kwargs["json"]
    assert chat_call_payload["options"]["num_ctx"] == 32768
    AgentLLM._context_length_cache.clear()


@pytest.mark.asyncio
async def test_agent_llm_get_context_length_handles_errors_and_non_ollama():
    AgentLLM._context_length_cache.clear()
    cloud_llm = AgentLLM(model="gpt-4o", provider="openai")
    assert await cloud_llm.get_context_length() is None

    ollama_llm = AgentLLM(model="offline:latest", provider="ollama")
    mock_client = AsyncMock()
    mock_client.post.side_effect = RuntimeError("connection refused")
    mock_client.__aenter__.return_value = mock_client
    mock_client.__aexit__.return_value = False

    with patch("agent.llm.httpx.AsyncClient", return_value=mock_client):
        assert await ollama_llm.get_context_length() is None


@pytest.mark.asyncio
async def test_agent_llm_emits_llm_span_with_token_counts_for_providers():
    import json

    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from telemetry.manager import TelemetryManager

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    mgr = TelemetryManager()
    mgr._tracer_provider = provider

    # 1. Ollama non-streaming
    ollama_resp = MagicMock()
    ollama_resp.raise_for_status = MagicMock()
    ollama_resp.json.return_value = {
        "message": {"content": "ollama reply"},
        "prompt_eval_count": 40,
        "eval_count": 15,
    }
    mock_client = AsyncMock()
    mock_client.post.return_value = ollama_resp
    mock_client.__aenter__.return_value = mock_client
    mock_client.__aexit__.return_value = False

    with patch("telemetry.spans.get_telemetry_manager", return_value=mgr), \
         patch("agent.llm.httpx.AsyncClient", return_value=mock_client):
        out = await AgentLLM(model="qwen2.5:3b", provider="ollama").agenerate([{"role": "user", "content": "hi"}])
    assert out == "ollama reply"

    # 2. OpenAI streaming with stream_options usage chunk
    async def _aiter_openai_lines():
        yield 'data: {"choices": [{"delta": {"content": "hello "}}]}'
        yield 'data: {"choices": [{"delta": {"content": "world"}}]}'
        yield 'data: {"choices": [], "usage": {"prompt_tokens": 25, "completion_tokens": 10, "total_tokens": 35}}'
        yield "data: [DONE]"

    stream_resp = MagicMock()
    stream_resp.raise_for_status = MagicMock()
    stream_resp.aiter_lines = _aiter_openai_lines
    stream_cm = AsyncMock()
    stream_cm.__aenter__.return_value = stream_resp
    stream_cm.__aexit__.return_value = False

    stream_client = AsyncMock()
    stream_client.stream = MagicMock(return_value=stream_cm)
    stream_client.__aenter__.return_value = stream_client
    stream_client.__aexit__.return_value = False

    with patch("telemetry.spans.get_telemetry_manager", return_value=mgr), \
         patch("agent.llm.httpx.AsyncClient", return_value=stream_client):
        out2 = await AgentLLM(model="gpt-4o-mini", provider="openai", token_callback=lambda _: None).agenerate(
            [{"role": "user", "content": "hi"}]
        )
    assert out2 == "hello world"
    assert stream_client.stream.call_args.kwargs["json"]["stream_options"] == {"include_usage": True}

    # 3. Anthropic streaming
    async def _aiter_anthropic_lines():
        yield 'data: ' + json.dumps({"type": "message_start", "message": {"usage": {"input_tokens": 30}}})
        yield 'data: ' + json.dumps({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "claude"}})
        yield 'data: ' + json.dumps({"type": "message_delta", "usage": {"output_tokens": 12}})

    anth_resp = MagicMock()
    anth_resp.raise_for_status = MagicMock()
    anth_resp.aiter_lines = _aiter_anthropic_lines
    anth_cm = AsyncMock()
    anth_cm.__aenter__.return_value = anth_resp
    anth_cm.__aexit__.return_value = False
    anth_client = AsyncMock()
    anth_client.stream = MagicMock(return_value=anth_cm)
    anth_client.__aenter__.return_value = anth_client
    anth_client.__aexit__.return_value = False

    with patch("telemetry.spans.get_telemetry_manager", return_value=mgr), \
         patch("agent.llm.httpx.AsyncClient", return_value=anth_client):
        out3 = await AgentLLM(model="claude-3-5-sonnet", provider="anthropic", token_callback=lambda _: None).agenerate(
            [{"role": "user", "content": "hi"}]
        )
    assert out3 == "claude"

    spans = exporter.get_finished_spans()
    assert len(spans) == 3
    a0, a1, a2 = [dict(s.attributes or {}) for s in spans]
    assert (a0["llm.token_count.prompt"], a0["llm.token_count.completion"], a0["llm.token_count.total"]) == (40, 15, 55)
    assert (a1["llm.token_count.prompt"], a1["llm.token_count.completion"], a1["llm.token_count.total"]) == (25, 10, 35)
    assert (a2["llm.token_count.prompt"], a2["llm.token_count.completion"], a2["llm.token_count.total"]) == (30, 12, 42)


@pytest.mark.asyncio
async def test_agent_llm_openai_null_content_and_gpt_oss_reasoning_effort():
    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.json.return_value = {
        "choices": [{"message": {"role": "assistant", "content": None, "reasoning": "truncated"}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
    }

    mock_client = AsyncMock()
    mock_client.post.return_value = mock_response
    mock_client.__aenter__.return_value = mock_client
    mock_client.__aexit__.return_value = False

    with patch("agent.llm.httpx.AsyncClient", return_value=mock_client):
        out = await AgentLLM(model="gpt-oss-120b", provider="openai", base_url="https://example.com/v1").agenerate(
            [{"role": "user", "content": "hi"}],
            max_tokens=1500,
        )

    assert out == ""
    sent_payload = mock_client.post.call_args.kwargs["json"]
    assert sent_payload["reasoning_effort"] == "low"
    assert sent_payload["max_tokens"] == 3000


@pytest.mark.asyncio
async def test_agent_llm_ollama_probing_generalizes_thinking_by_capabilities(monkeypatch):
    AgentLLM._ollama_capabilities_cache.clear()
    AgentLLM._context_length_cache.clear()
    monkeypatch.setenv("THINKING_LEVEL", "off")

    thinking_show = MagicMock()
    thinking_show.raise_for_status = MagicMock()
    thinking_show.json.return_value = {"capabilities": ["completion", "tools", "thinking"]}

    plain_show = MagicMock()
    plain_show.raise_for_status = MagicMock()
    plain_show.json.return_value = {"capabilities": ["completion", "tools"]}

    chat_resp = MagicMock()
    chat_resp.status_code = 200
    chat_resp.raise_for_status = MagicMock()
    chat_resp.json.return_value = {"message": {"content": "ok"}}

    mock_client = AsyncMock()
    mock_client.post.side_effect = [thinking_show, chat_resp, plain_show, chat_resp]
    mock_client.__aenter__.return_value = mock_client
    mock_client.__aexit__.return_value = False

    with patch("agent.llm.httpx.AsyncClient", return_value=mock_client):
        await AgentLLM(model="custom-thinker:7b", provider="ollama").agenerate(
            [{"role": "user", "content": "hi"}]
        )
        first_chat = mock_client.post.call_args_list[1].kwargs["json"]
        assert first_chat["think"] is False

        await AgentLLM(model="llama3.2:3b", provider="ollama").agenerate(
            [{"role": "user", "content": "hi"}]
        )
        second_chat = mock_client.post.call_args_list[3].kwargs["json"]
        assert "think" not in second_chat

    # Explicit thinking_level="high" enables think=True for cached thinking-capable model
    mock_client2 = AsyncMock()
    mock_client2.post.return_value = chat_resp
    mock_client2.__aenter__.return_value = mock_client2
    mock_client2.__aexit__.return_value = False
    with patch("agent.llm.httpx.AsyncClient", return_value=mock_client2):
        await AgentLLM(
            model="custom-thinker:7b", provider="ollama", thinking_level="high"
        ).agenerate([{"role": "user", "content": "hi"}])
        assert mock_client2.post.call_args.kwargs["json"]["think"] is True

    AgentLLM._ollama_capabilities_cache.clear()


@pytest.mark.asyncio
async def test_agent_llm_openai_thinking_level_and_400_fallback(monkeypatch):
    AgentLLM._openai_unsupported_reasoning_cache.clear()
    monkeypatch.setenv("THINKING_LEVEL", "medium")

    bad_resp = MagicMock()
    bad_resp.status_code = 400
    bad_resp.raise_for_status = MagicMock()

    ok_resp = MagicMock()
    ok_resp.status_code = 200
    ok_resp.raise_for_status = MagicMock()
    ok_resp.json.return_value = {
        "choices": [{"message": {"role": "assistant", "content": "done"}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
    }

    mock_client = AsyncMock()
    mock_client.post.side_effect = [bad_resp, ok_resp]
    mock_client.__aenter__.return_value = mock_client
    mock_client.__aexit__.return_value = False

    with patch("agent.llm.httpx.AsyncClient", return_value=mock_client):
        out = await AgentLLM(
            model="strict-proxy-model", provider="openai", base_url="https://example.com/v1"
        ).agenerate([{"role": "user", "content": "hi"}])

    assert out == "done"
    assert mock_client.post.call_count == 2
    assert mock_client.post.call_args_list[0].kwargs["json"]["reasoning_effort"] == "medium"
    assert "reasoning_effort" not in mock_client.post.call_args_list[1].kwargs["json"]
    AgentLLM._openai_unsupported_reasoning_cache.clear()
