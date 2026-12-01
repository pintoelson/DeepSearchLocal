"""Local JSON persistence store for completed DeepSearch-Local research sessions."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)
SESSION_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


class SessionRecord(BaseModel):
    """Full persisted research dossier for a completed session."""

    session_id: str
    topic: str
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    wall_clock_seconds: float = 0.0
    iterations: int = 0
    max_iterations: int = 2
    provider: str = "ollama"
    model: str = "deepsearch-3b:latest"
    outline: list[str] = Field(default_factory=list)
    search_queries: list[str] = Field(default_factory=list)
    scraped_urls: list[str] = Field(default_factory=list)
    citation_map: dict[str, dict[str, str]] = Field(default_factory=dict)
    evidence_chunks: list[dict[str, Any]] = Field(default_factory=list)
    section_contexts: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    final_report: str = ""
    trace_id: str | None = None
    trace_url: str | None = None


class SessionSummary(BaseModel):
    """Lightweight summary metadata displayed in the workbench session list."""

    session_id: str
    topic: str
    created_at: str
    wall_clock_seconds: float
    iterations: int
    provider: str
    model: str
    citation_count: int
    source_count: int


class SessionStore:
    """Thread-safe local filesystem store for research sessions under data/sessions/."""

    def __init__(self, base_dir: Path | str | None = None) -> None:
        resolved = base_dir or os.getenv("SESSIONS_DIR", "data/sessions")
        self.base_dir = Path(resolved)
        self._lock = threading.Lock()

    def _validate_session_id(self, session_id: str) -> Path:
        if not SESSION_ID_PATTERN.fullmatch(session_id):
            raise ValueError(f"Invalid session_id format: {session_id!r}")
        return self.base_dir / f"{session_id}.json"

    def save_session(self, record: SessionRecord) -> SessionRecord:
        """Persist a completed SessionRecord atomically to disk."""
        target = self._validate_session_id(record.session_id)
        with self._lock:
            self.base_dir.mkdir(parents=True, exist_ok=True)
            tmp_path = target.with_suffix(".json.tmp")
            payload = record.model_dump_json(indent=2)
            tmp_path.write_text(payload, encoding="utf-8")
            tmp_path.replace(target)
        return record

    def list_sessions(self, limit: int = 50) -> list[SessionSummary]:
        """List saved research sessions ordered newest-first."""
        if not self.base_dir.is_dir():
            return []

        summaries: list[SessionSummary] = []
        with self._lock:
            files = sorted(
                self.base_dir.glob("*.json"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for path in files[:limit]:
                try:
                    raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
                    record = SessionRecord.model_validate(raw)
                    summaries.append(
                        SessionSummary(
                            session_id=record.session_id,
                            topic=record.topic,
                            created_at=record.created_at,
                            wall_clock_seconds=record.wall_clock_seconds,
                            iterations=record.iterations,
                            provider=record.provider,
                            model=record.model,
                            citation_count=len(record.citation_map),
                            source_count=len(record.scraped_urls),
                        )
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Skipping unreadable session file %s: %s", path.name, exc)

        summaries.sort(key=lambda s: s.created_at, reverse=True)
        return summaries

    def get_session(self, session_id: str) -> SessionRecord | None:
        """Load a single persisted SessionRecord by ID."""
        target = self._validate_session_id(session_id)
        with self._lock:
            if not target.is_file():
                return None
            raw = json.loads(target.read_text(encoding="utf-8"))
            return SessionRecord.model_validate(raw)

    def delete_session(self, session_id: str) -> bool:
        """Delete a persisted session file if it exists."""
        target = self._validate_session_id(session_id)
        with self._lock:
            if not target.is_file():
                return False
            target.unlink()
            return True


_default_store: SessionStore | None = None


def get_session_store() -> SessionStore:
    """FastAPI dependency returning the singleton SessionStore."""
    global _default_store
    if _default_store is None:
        _default_store = SessionStore()
    return _default_store
