"""Arize Phoenix telemetry and OpenInference distributed tracing for DeepSearch-Local."""

from __future__ import annotations

from telemetry.manager import TelemetryManager, get_telemetry_manager
from telemetry.spans import rag_retrieval_span, rerank_span, tool_span

__all__ = [
    "TelemetryManager",
    "get_telemetry_manager",
    "rag_retrieval_span",
    "rerank_span",
    "tool_span",
]
