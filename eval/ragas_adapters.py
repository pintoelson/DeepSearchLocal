"""Ragas LLM judge and CPU FastEmbed embedding adapters for DeepSearch-Local."""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass
from typing import Any

import instructor
from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.embeddings import BaseRagasEmbedding
from ragas.llms import InstructorBaseRagasLLM, llm_factory

from rag.embeddings import CPUEmbeddingPipeline

load_dotenv()

logger = logging.getLogger(__name__)

DEFAULT_RWTH_BASE_URL = "https://chat.kiconnect.nrw/api/v1"
DEFAULT_GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


@dataclass(frozen=True)
class JudgeConfig:
    """Resolved provider configuration for the Ragas Judge LLM."""

    provider: str
    model: str
    base_url: str
    api_key: str
    instructor_mode: instructor.Mode = instructor.Mode.JSON

    @property
    def label(self) -> str:
        return f"{self.provider}/{self.model}"


def _clean_api_key(raw: str | None) -> str:
    val = (raw or "").strip()
    if not val or val.startswith("your_"):
        return ""
    return val


def resolve_judge_configs(
    preferred_provider: str | None = None,
    preferred_model: str | None = None,
) -> list[JudgeConfig]:
    """Build ordered list of available cloud Judge LLM configs from environment.

    Priority order (unless overridden by `preferred_provider`):
    1. RWTH-GPT (KI-Connect NRW OpenAI-compatible API)
    2. Google Gemini (OpenAI-compatible endpoint)
    3. OpenRouter
    """
    candidates: list[JudgeConfig] = []

    rwth_key = _clean_api_key(os.getenv("RWTH_GPT_API_KEY"))
    if rwth_key:
        candidates.append(
            JudgeConfig(
                provider="rwth-gpt",
                model=(
                    preferred_model
                    if preferred_provider == "rwth-gpt" and preferred_model
                    else os.getenv("RAGAS_RWTH_MODEL", "qwen3.8-27b")
                ),
                base_url=(os.getenv("RWTH_GPT_BASE_URL") or DEFAULT_RWTH_BASE_URL).rstrip("/"),
                api_key=rwth_key,
                instructor_mode=instructor.Mode.MD_JSON,
            )
        )

    gemini_key = _clean_api_key(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    if gemini_key:
        candidates.append(
            JudgeConfig(
                provider="gemini",
                model=(
                    preferred_model
                    if preferred_provider == "gemini" and preferred_model
                    else os.getenv("RAGAS_GEMINI_MODEL", "gemini-2.5-flash")
                ),
                base_url=DEFAULT_GEMINI_OPENAI_BASE_URL,
                api_key=gemini_key,
                instructor_mode=instructor.Mode.JSON,
            )
        )

    openrouter_key = _clean_api_key(os.getenv("OPENROUTER_API_KEY"))
    if openrouter_key:
        candidates.append(
            JudgeConfig(
                provider="openrouter",
                model=(
                    preferred_model
                    if preferred_provider == "openrouter" and preferred_model
                    else os.getenv("RAGAS_OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct")
                ),
                base_url=DEFAULT_OPENROUTER_BASE_URL,
                api_key=openrouter_key,
                instructor_mode=instructor.Mode.MD_JSON,
            )
        )

    if preferred_provider and preferred_provider.strip().lower() == "ollama":
        ollama_base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        candidates.insert(
            0,
            JudgeConfig(
                provider="ollama",
                model=preferred_model or os.getenv("RAGAS_OLLAMA_MODEL", "qwen2.5:3b"),
                base_url=f"{ollama_base}/v1",
                api_key="ollama",
                instructor_mode=instructor.Mode.MD_JSON,
            ),
        )

    if preferred_provider and preferred_provider.strip().lower() != "ollama":
        norm = preferred_provider.strip().lower()
        prioritized = [c for c in candidates if c.provider == norm]
        rest = [c for c in candidates if c.provider != norm]
        candidates = prioritized + rest

    return candidates


def build_ragas_llm(
    config: JudgeConfig,
    timeout: float | None = None,
    max_tokens: int | None = None,
) -> InstructorBaseRagasLLM:
    """Instantiate a Ragas InstructorBaseRagasLLM backed by AsyncOpenAI."""
    resolved_timeout = (
        timeout
        if timeout is not None
        else float(os.getenv("RAGAS_JUDGE_TIMEOUT", "240.0"))
    )
    env_max_tokens = os.getenv("RAGAS_JUDGE_MAX_TOKENS")
    if max_tokens is not None:
        resolved_max_tokens = max_tokens
    elif env_max_tokens:
        resolved_max_tokens = int(env_max_tokens)
    elif config.provider == "openrouter":
        resolved_max_tokens = 2048
    else:
        resolved_max_tokens = 8192
    client = AsyncOpenAI(
        api_key=config.api_key,
        base_url=config.base_url,
        timeout=resolved_timeout,
        max_retries=2,
    )
    extra_kwargs: dict[str, Any] = {
        "temperature": 0.0,
        "max_tokens": resolved_max_tokens,
    }
    # Gemini 2.5 Flash consumes output budget on thinking tokens unless reasoning_effort is set
    if config.provider == "gemini" and "2.5" in config.model:
        extra_kwargs["reasoning_effort"] = "none"

    return llm_factory(
        model=config.model,
        provider="openai",
        client=client,
        adapter="instructor",
        mode=config.instructor_mode,
        **extra_kwargs,
    )


class FastEmbedRagasEmbeddings(BaseRagasEmbedding):
    """Ragas BaseRagasEmbedding adapter running CPU-offloaded FastEmbed (BAAI/bge-small-en-v1.5).

    Uses zero GPU VRAM so evaluation never competes with the local 3B SLM.
    """

    def __init__(
        self,
        pipeline: CPUEmbeddingPipeline | None = None,
        model_name: str | None = None,
    ) -> None:
        super().__init__()
        self.pipeline = pipeline or CPUEmbeddingPipeline(
            dense_model_name=model_name
            or os.getenv("EMBEDDING_MODEL_NAME", CPUEmbeddingPipeline.DEFAULT_DENSE_MODEL)
        )

    def embed_text(self, text: str, **kwargs: Any) -> list[float]:
        """Synchronously embed a single text string on CPU."""
        return self.pipeline.embed_query_dense(text)

    async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
        """Asynchronously embed a single text string on CPU without blocking the event loop."""
        return await asyncio.to_thread(self.pipeline.embed_query_dense, text)

    def embed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        """Batch-embed multiple texts via FastEmbed ONNX Runtime on CPU."""
        if not texts:
            return []
        return self.pipeline.embed_chunks_dense(texts)

    async def aembed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        """Asynchronously batch-embed multiple texts via FastEmbed ONNX Runtime on CPU."""
        if not texts:
            return []
        return await asyncio.to_thread(self.pipeline.embed_chunks_dense, texts)
