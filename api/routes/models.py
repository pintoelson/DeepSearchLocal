"""Provider preset and local Ollama model discovery routes."""

from __future__ import annotations

import os
from typing import Any

import httpx
from fastapi import APIRouter

router = APIRouter(prefix="/api/models", tags=["models"])


def _has_env(var_name: str) -> bool:
    val = os.getenv(var_name, "").strip()
    return bool(val) and not val.startswith("your_")


async def fetch_ollama_models(ollama_base_url: str) -> tuple[str, list[str]]:
    """Query local Ollama /api/tags endpoint with short timeout."""
    target = f"{ollama_base_url.rstrip('/')}/api/tags"
    try:
        async with httpx.AsyncClient(timeout=1.5) as client:
            resp = await client.get(target)
            resp.raise_for_status()
            data = resp.json()
            models = [
                str(item.get("name", "")).strip()
                for item in data.get("models", [])
                if item.get("name")
            ]
            return "online", models
    except Exception:  # noqa: BLE001
        return "offline", []


@router.get("")
async def list_models_and_providers() -> dict[str, Any]:
    """Return default model config, locally installed Ollama models, and optional cloud presets."""
    default_provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower() or "ollama"
    default_model = os.getenv("MODEL_NAME", "deepsearch-3b:latest").strip() or "deepsearch-3b:latest"
    ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()
    vllm_base_url = os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1").strip()

    ollama_status, ollama_models = await fetch_ollama_models(ollama_base_url)

    return {
        "default_provider": default_provider,
        "default_model": default_model,
        "ollama_status": ollama_status,
        "ollama_base_url": ollama_base_url,
        "ollama_models": ollama_models,
        "providers": [
            {
                "id": "ollama",
                "label": "Ollama (Local)",
                "requires_api_key": False,
                "default_base_url": ollama_base_url,
                "has_env_key": False,
                "suggested_models": ollama_models or [default_model, "qwen2.5:3b", "llama3.2:3b"],
            },
            {
                "id": "openrouter",
                "label": "OpenRouter",
                "requires_api_key": True,
                "default_base_url": "https://openrouter.ai/api/v1",
                "has_env_key": _has_env("OPENROUTER_API_KEY"),
                "suggested_models": [
                    os.getenv("CLOUD_BASELINE_MODEL", "meta-llama/llama-3.3-70b-instruct"),
                    "anthropic/claude-3.5-sonnet",
                    "openai/gpt-4o-mini",
                    "google/gemini-2.5-flash",
                ],
            },
            {
                "id": "openai",
                "label": "OpenAI",
                "requires_api_key": True,
                "default_base_url": "https://api.openai.com/v1",
                "has_env_key": _has_env("OPENAI_API_KEY"),
                "suggested_models": ["gpt-4o-mini", "gpt-4o", "o3-mini"],
            },
            {
                "id": "anthropic",
                "label": "Anthropic",
                "requires_api_key": True,
                "default_base_url": "https://api.anthropic.com",
                "has_env_key": _has_env("ANTHROPIC_API_KEY"),
                "suggested_models": [
                    "claude-3-5-sonnet-latest",
                    "claude-3-5-haiku-latest",
                ],
            },
            {
                "id": "custom",
                "label": "Custom OpenAI-Compatible",
                "requires_api_key": False,
                "default_base_url": os.getenv("RWTH_GPT_BASE_URL", vllm_base_url),
                "has_env_key": _has_env("RWTH_GPT_API_KEY"),
                "suggested_models": [],
            },
        ],
    }
