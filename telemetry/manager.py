"""Arize Phoenix lifecycle manager and OpenInference instrumentation for DeepSearch-Local."""

from __future__ import annotations

import logging
import os
import uuid
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

try:
    import phoenix as px
    from openinference.instrumentation.langchain import LangChainInstrumentor
    from phoenix.otel import register as register_phoenix_tracer

    HAS_PHOENIX = True
except ImportError:
    HAS_PHOENIX = False


@dataclass
class TraceSession:
    """Represents an active research trace session in Phoenix."""

    trace_id: str
    session_id: str
    project_name: str
    trace_url: str


class TelemetryManager:
    """Manages embedded Arize Phoenix server lifecycle and OpenInference tracing."""

    _instance: TelemetryManager | None = None

    def __init__(self) -> None:
        self.enabled = os.getenv("PHOENIX_ENABLED", "true").lower() in ("true", "1", "yes")
        self.host = os.getenv("PHOENIX_HOST", "127.0.0.1")
        self.port = int(os.getenv("PHOENIX_PORT", "6006"))
        self.project_name = os.getenv("PHOENIX_PROJECT_NAME", "deepsearch-local")
        self.database_url = os.getenv("PHOENIX_DATABASE_URL", "sqlite:///data/phoenix.db")

        self._session: Any = None
        self._tracer_provider: Any = None
        self._instrumentor: Any = None
        self._is_started: bool = False

    @classmethod
    def get_instance(cls) -> TelemetryManager:
        """Get or create singleton instance."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @property
    def is_active(self) -> bool:
        """Check if Phoenix telemetry is actively initialized."""
        return self.enabled and self._is_started

    def start(self) -> None:
        """Start embedded Arize Phoenix server and instrument LangChain/LangGraph."""
        if not self.enabled:
            logger.info("Arize Phoenix telemetry is disabled via PHOENIX_ENABLED=false")
            return

        if not HAS_PHOENIX:
            logger.warning("arize-phoenix or openinference is not installed. Telemetry will be no-op.")
            return

        if self._is_started:
            logger.debug("Phoenix telemetry is already started.")
            return

        try:
            # Ensure SQLite persistence directory exists
            os.makedirs("data", exist_ok=True)

            # Export Phoenix configuration environment variables
            os.environ["PHOENIX_PORT"] = str(self.port)
            os.environ["PHOENIX_HOST"] = self.host
            os.environ["PHOENIX_SQL_DATABASE_URL"] = self.database_url

            # Check if Phoenix app is already running
            active = px.active_session()
            if active is not None:
                self._session = active
                logger.info("Found existing active Phoenix session on port %s", self.port)
            else:
                logger.info(
                    "Starting embedded Arize Phoenix server on %s:%s (project=%s)...",
                    self.host,
                    self.port,
                    self.project_name,
                )
                self._session = px.launch_app(
                    host=self.host,
                    run_in_thread=True,
                    use_temp_dir=False,
                )

            # Register OpenTelemetry Tracer Provider with Phoenix
            endpoint = f"http://{self.host}:{self.port}/v1/traces"
            self._tracer_provider = register_phoenix_tracer(
                project_name=self.project_name,
                endpoint=endpoint,
                set_global_tracer_provider=True,
            )

            # Automatically instrument LangGraph and LangChain nodes/chains
            self._instrumentor = LangChainInstrumentor()
            if not self._instrumentor.is_instrumented_by_opentelemetry:
                self._instrumentor.instrument(tracer_provider=self._tracer_provider)

            self._is_started = True
            logger.info(
                "Arize Phoenix telemetry successfully active at http://%s:%s/projects/%s",
                self.host,
                self.port,
                self.project_name,
            )
        except Exception:
            logger.exception("Failed to start Arize Phoenix telemetry")
            self._is_started = False

    def stop(self) -> None:
        """Stop Phoenix server and clean up instrumentation."""
        if not self._is_started:
            return

        try:
            if self._instrumentor and self._instrumentor.is_instrumented_by_opentelemetry:
                self._instrumentor.uninstrument()

            if HAS_PHOENIX:
                px.close_app()

            self._is_started = False
            self._session = None
            logger.info("Arize Phoenix telemetry stopped.")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Error stopping Arize Phoenix telemetry: %s", exc)

    def get_trace_url(self, trace_id: str | None = None) -> str:
        """Generate direct hyperlink to Phoenix UI for a specific trace or project."""
        base_url = f"http://{self.host}:{self.port}"
        if not trace_id:
            return f"{base_url}/projects/{self.project_name}"
        return f"{base_url}/projects/{self.project_name}/traces/{trace_id}"

    def create_trace_session(self, session_id: str | None = None) -> TraceSession:
        """Create a new trace session with deterministic IDs and URL."""
        sess_id = session_id or uuid.uuid4().hex[:8]
        # OpenInference trace ID format (32-character hex)
        trace_id = uuid.uuid4().hex
        trace_url = self.get_trace_url(trace_id=trace_id)

        return TraceSession(
            trace_id=trace_id,
            session_id=sess_id,
            project_name=self.project_name,
            trace_url=trace_url,
        )


def get_telemetry_manager() -> TelemetryManager:
    """Factory dependency helper for retrieving the TelemetryManager singleton."""
    return TelemetryManager.get_instance()
