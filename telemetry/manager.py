"""Arize Phoenix lifecycle manager and OpenInference instrumentation for DeepSearch-Local."""

from __future__ import annotations

import contextlib
import logging
import os
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

try:
    import phoenix as px
    from openinference.instrumentation.langchain import LangChainInstrumentor
    from opentelemetry import trace as otel_trace
    from opentelemetry.trace import Status, StatusCode
    from phoenix.otel import register as register_phoenix_tracer

    HAS_PHOENIX = True
except ImportError:
    HAS_PHOENIX = False


def _resolve_database_url(raw_url: str | None) -> str:
    """Resolve Phoenix database URL, normalizing relative sqlite paths to PROJECT_ROOT."""
    value = (raw_url or "").strip() or "sqlite:///data/phoenix.db"
    if value.startswith("sqlite:///") and not value.startswith("sqlite:////"):
        rel_path = value[len("sqlite:///") :]
        if rel_path and rel_path != ":memory:":
            abs_path = (PROJECT_ROOT / rel_path).resolve()
            return f"sqlite:///{abs_path}"
    return value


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
        self.host = os.getenv("PHOENIX_HOST", "127.0.0.1").strip() or "127.0.0.1"
        self.port = int(os.getenv("PHOENIX_PORT", "6006"))
        self.project_name = os.getenv("PHOENIX_PROJECT_NAME", "deepsearch-local").strip() or "deepsearch-local"
        self.database_url = _resolve_database_url(
            os.getenv("PHOENIX_SQL_DATABASE_URL") or os.getenv("PHOENIX_DATABASE_URL")
        )

        self._session: Any = None
        self._tracer_provider: Any = None
        self._instrumentor: Any = None
        self._is_started: bool = False
        self._attached_external: bool = False
        self._cached_project_id: str | None = None
        self._last_error: str | None = None

    @classmethod
    def get_instance(cls) -> TelemetryManager:
        """Get or create singleton instance."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @property
    def connect_host(self) -> str:
        """Loopback host usable by local clients when bound to wildcard addresses."""
        if self.host in ("0.0.0.0", "::", ""):
            return "127.0.0.1"
        return self.host

    @property
    def base_url(self) -> str:
        """Base HTTP URL for the Arize Phoenix server."""
        return f"http://{self.connect_host}:{self.port}"

    @property
    def last_error(self) -> str | None:
        """Most recent startup diagnostic error, if any."""
        return self._last_error

    @property
    def is_owned_embedded(self) -> bool:
        """Return True if this process launched and owns the embedded Phoenix server."""
        return self._session is not None and not self._attached_external

    @property
    def is_active(self) -> bool:
        """Check if Phoenix telemetry is actively initialized and backed by a live server."""
        if not (self.enabled and self._is_started):
            return False
        if self._session is not None:
            return bool(getattr(self._session, "active", False))
        return self._attached_external

    def probe_http(self, timeout: float = 1.2) -> bool:
        """Return True if an Arize Phoenix HTTP server responds at base_url."""
        try:
            resp = httpx.get(f"{self.base_url}/", timeout=timeout)
            return resp.status_code < 500
        except Exception:  # noqa: BLE001
            return False

    def _is_phoenix_listening(self, timeout: float = 1.2) -> bool:
        """Check whether the server on base_url is specifically Arize Phoenix."""
        try:
            resp = httpx.get(f"{self.base_url}/v1/projects", timeout=timeout)
            return resp.status_code < 500 and (
                "x-phoenix-server-version" in resp.headers or "data" in resp.text
            )
        except Exception:  # noqa: BLE001
            return False

    def resolve_project_id(self, create_if_missing: bool = False) -> str | None:
        """Resolve the Relay global project node ID (e.g. UHJvamVjdDoy) for UI routing."""
        if self._cached_project_id:
            return self._cached_project_id

        encoded_name = quote(self.project_name, safe="")
        project_url = f"{self.base_url}/v1/projects/{encoded_name}"
        try:
            resp = httpx.get(project_url, timeout=1.5)
            if resp.status_code == 200:
                pid = (resp.json().get("data") or {}).get("id")
                if isinstance(pid, str) and pid:
                    self._cached_project_id = pid
                    return pid
            elif resp.status_code == 404 and create_if_missing:
                create_resp = httpx.post(
                    f"{self.base_url}/v1/projects",
                    json={"name": self.project_name},
                    timeout=1.5,
                )
                if create_resp.status_code in (200, 201):
                    pid = (create_resp.json().get("data") or {}).get("id")
                    if isinstance(pid, str) and pid:
                        self._cached_project_id = pid
                        return pid
        except Exception as exc:  # noqa: BLE001
            logger.debug("Could not resolve Phoenix project ID for %s: %s", self.project_name, exc)

        return None

    def get_tracer(self, name: str) -> Any:
        """Return an OpenTelemetry tracer bound to Phoenix's isolated TracerProvider."""
        if self._tracer_provider is not None:
            return self._tracer_provider.get_tracer(name)
        if HAS_PHOENIX:
            return otel_trace.get_tracer(name)
        return None

    def force_flush(self, timeout_millis: int = 2000) -> None:
        """Flush buffered OpenTelemetry spans to Phoenix when batch exporting is active."""
        if self._tracer_provider is not None and hasattr(self._tracer_provider, "force_flush"):
            try:
                self._tracer_provider.force_flush(timeout_millis=timeout_millis)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Phoenix tracer force_flush error: %s", exc)

    def start(self) -> None:
        """Start or attach to Arize Phoenix server and instrument LangChain/LangGraph."""
        self._last_error = None
        if not self.enabled:
            logger.info("Arize Phoenix telemetry is disabled via PHOENIX_ENABLED=false")
            return

        if not HAS_PHOENIX:
            self._last_error = "arize-phoenix or openinference packages are not installed"
            logger.warning("%s. Telemetry will be no-op.", self._last_error)
            return

        if self.is_active:
            logger.debug("Phoenix telemetry is already started.")
            return

        try:
            data_dir = (PROJECT_ROOT / "data").resolve()
            os.makedirs(data_dir, exist_ok=True)

            # Export Phoenix configuration environment variables
            os.environ["PHOENIX_PORT"] = str(self.port)
            os.environ["PHOENIX_HOST"] = self.host
            os.environ["PHOENIX_WORKING_DIR"] = str(data_dir)
            os.environ["PHOENIX_SQL_DATABASE_URL"] = self.database_url

            active = px.active_session()
            if active is not None and getattr(active, "active", False):
                self._session = active
                self._attached_external = False
                logger.info("Found existing active Phoenix session on port %s", self.port)
            elif self._is_phoenix_listening():
                self._session = None
                self._attached_external = True
                logger.info("Attached to external Arize Phoenix server at %s", self.base_url)
            else:
                self._attached_external = False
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
                if self._session is None or not getattr(self._session, "active", False):
                    self._is_started = False
                    self._last_error = (
                        f"Arize Phoenix failed to start on {self.host}:{self.port} "
                        "(port may already be in use by another process)"
                    )
                    logger.error(self._last_error)
                    return

                ready = False
                for _ in range(10):
                    if self.probe_http(timeout=0.5):
                        ready = True
                        break
                    time.sleep(0.2)

                if not ready:
                    self._is_started = False
                    self._last_error = f"Arize Phoenix did not respond on {self.base_url} after launch"
                    logger.error(self._last_error)
                    return

            # Register isolated OpenTelemetry TracerProvider (avoids FastAPI /health span spam)
            endpoint = f"{self.base_url}/v1/traces"
            self._tracer_provider = register_phoenix_tracer(
                project_name=self.project_name,
                endpoint=endpoint,
                batch=True,
                set_global_tracer_provider=False,
                verbose=False,
            )

            # Instrument LangGraph and LangChain nodes/chains against our TracerProvider
            self._instrumentor = LangChainInstrumentor()
            if not self._instrumentor.is_instrumented_by_opentelemetry:
                self._instrumentor.instrument(tracer_provider=self._tracer_provider)

            self._is_started = True
            self._cached_project_id = None
            self.resolve_project_id(create_if_missing=True)
            logger.info("Arize Phoenix telemetry active at %s", self.get_trace_url())
        except Exception as exc:
            logger.exception("Failed to start Arize Phoenix telemetry")
            self._is_started = False
            self._last_error = str(exc)

    def stop(self) -> None:
        """Stop embedded Phoenix server and clean up instrumentation."""
        if not self._is_started and self._session is None:
            return

        try:
            self.force_flush()
            if self._instrumentor and self._instrumentor.is_instrumented_by_opentelemetry:
                self._instrumentor.uninstrument()

            if HAS_PHOENIX and self.is_owned_embedded:
                px.close_app()

            self._is_started = False
            self._attached_external = False
            self._session = None
            self._tracer_provider = None
            self._cached_project_id = None
            logger.info("Arize Phoenix telemetry stopped.")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Error stopping Arize Phoenix telemetry: %s", exc)

    def get_trace_url(self, trace_id: str | None = None, *, resolve_remote: bool = True) -> str:
        """Generate direct hyperlink to Phoenix UI using Relay global project node ID."""
        project_id = self._cached_project_id
        if not project_id and resolve_remote:
            project_id = self.resolve_project_id(create_if_missing=False)

        if not project_id:
            return f"{self.base_url}/"
        if not trace_id:
            return f"{self.base_url}/projects/{project_id}"
        return f"{self.base_url}/projects/{project_id}/traces/{trace_id}"

    def create_trace_session(self, session_id: str | None = None) -> TraceSession:
        """Create a TraceSession metadata record with resolved Phoenix deep-link URL."""
        sess_id = session_id or uuid.uuid4().hex[:8]
        trace_id = uuid.uuid4().hex
        trace_url = self.get_trace_url(trace_id=trace_id)

        return TraceSession(
            trace_id=trace_id,
            session_id=sess_id,
            project_name=self.project_name,
            trace_url=trace_url,
        )

    @contextlib.contextmanager
    def research_trace_span(self, session_id: str, topic: str) -> Iterator[TraceSession]:
        """Start a root OpenTelemetry span for a research run and yield its real trace session."""
        tracer = self.get_tracer("deepsearch-local.agent")
        if not HAS_PHOENIX or tracer is None:
            yield self.create_trace_session(session_id=session_id)
            return

        attributes = {
            "openinference.span.kind": "CHAIN",
            "session.id": session_id,
            "input.value": topic,
        }
        with tracer.start_as_current_span(name="research:session", attributes=attributes) as span:
            span_ctx = span.get_span_context()
            if span_ctx is not None and span_ctx.is_valid and span_ctx.trace_id != 0:
                trace_id = format(span_ctx.trace_id, "032x")
            else:
                trace_id = uuid.uuid4().hex

            session = TraceSession(
                trace_id=trace_id,
                session_id=session_id,
                project_name=self.project_name,
                trace_url=self.get_trace_url(trace_id=trace_id),
            )
            try:
                yield session
                span.set_status(Status(StatusCode.OK))
            except Exception as exc:
                span.set_status(Status(StatusCode.ERROR, description=str(exc)))
                span.record_exception(exc)
                raise
            finally:
                self.force_flush()


def get_telemetry_manager() -> TelemetryManager:
    """Factory dependency helper for retrieving the TelemetryManager singleton."""
    return TelemetryManager.get_instance()
