"""Background lifecycle manager for local Ollama, Qdrant, and Arize Phoenix services."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

import httpx

from rag.vector_store import resolve_qdrant_mode
from telemetry.manager import get_telemetry_manager

logger = logging.getLogger(__name__)

ServiceName = Literal["ollama", "qdrant", "phoenix"]
ServiceLifecycleState = Literal["idle", "starting", "online", "error"]

LOCAL_HOSTNAMES = {"localhost", "127.0.0.1", "::1"}


def is_local_url(url: str) -> bool:
    """Return True if the target URL points to loopback/localhost."""
    try:
        parsed = urlparse(url)
        return (parsed.hostname or "").lower() in LOCAL_HOSTNAMES
    except Exception:  # noqa: BLE001
        return False


async def _probe_http(base_url: str, path: str) -> bool:
    target = f"{base_url.rstrip('/')}{path}"
    try:
        async with httpx.AsyncClient(timeout=1.2) as client:
            resp = await client.get(target)
            return resp.status_code < 500
    except Exception:  # noqa: BLE001
        return False


@dataclass
class ServiceRuntimeState:
    """Tracks live startup state and diagnostic error for one managed dependency."""

    state: ServiceLifecycleState = "idle"
    last_error: str | None = None


class ServiceManager:
    """Starts local dependencies asynchronously and stops session-owned processes on exit."""

    def __init__(self, project_root: Path | None = None) -> None:
        self.project_root = project_root or Path(__file__).resolve().parent.parent
        self._states: dict[ServiceName, ServiceRuntimeState] = {
            "ollama": ServiceRuntimeState(),
            "qdrant": ServiceRuntimeState(),
            "phoenix": ServiceRuntimeState(),
        }
        self._locks: dict[ServiceName, asyncio.Lock] = {
            "ollama": asyncio.Lock(),
            "qdrant": asyncio.Lock(),
            "phoenix": asyncio.Lock(),
        }
        self._tasks: dict[ServiceName, asyncio.Task[None]] = {}
        self._owned_ollama_proc: asyncio.subprocess.Process | None = None
        self._owned_qdrant_container: bool = False
        self._owned_phoenix: bool = False

    def get_state(self, name: ServiceName) -> ServiceRuntimeState:
        """Return current lifecycle state snapshot for a service."""
        return self._states[name]

    def start_service_background(self, name: ServiceName) -> ServiceRuntimeState:
        """Schedule non-blocking startup for a single service if not already active."""
        existing_task = self._tasks.get(name)
        if existing_task is not None and not existing_task.done():
            return self._states[name]

        self._states[name].state = "starting"
        self._states[name].last_error = None

        coro_map = {
            "ollama": self.ensure_ollama_started,
            "qdrant": self.ensure_qdrant_started,
            "phoenix": self.ensure_phoenix_started,
        }
        self._tasks[name] = asyncio.create_task(coro_map[name](), name=f"start-{name}")
        return self._states[name]

    def start_all_background(self) -> None:
        """Kick off non-blocking startup for Ollama, Qdrant (server mode only), and Phoenix."""
        if os.getenv("AUTO_START_SERVICES", "true").lower() not in ("true", "1", "yes"):
            # Still ensure Phoenix honors PHOENIX_ENABLED when auto-start is disabled
            self.start_service_background("phoenix")
            return

        if resolve_qdrant_mode() == "memory":
            self._states["qdrant"] = ServiceRuntimeState(state="online", last_error=None)
            services: tuple[ServiceName, ...] = ("ollama", "phoenix")
        else:
            services = ("ollama", "qdrant", "phoenix")

        for name in services:
            self.start_service_background(name)

    async def ensure_ollama_started(self) -> None:
        """Ensure local Ollama server is reachable, spawning `ollama serve` if offline."""
        async with self._locks["ollama"]:
            ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()
            if await _probe_http(ollama_url, "/"):
                self._states["ollama"] = ServiceRuntimeState(state="online", last_error=None)
                return

            if not is_local_url(ollama_url):
                self._states["ollama"] = ServiceRuntimeState(
                    state="error",
                    last_error=f"Cannot auto-start remote Ollama URL: {ollama_url}",
                )
                return

            ollama_bin = shutil.which("ollama")
            if not ollama_bin:
                self._states["ollama"] = ServiceRuntimeState(
                    state="error",
                    last_error="ollama binary not found in PATH",
                )
                return

            self._states["ollama"] = ServiceRuntimeState(state="starting", last_error=None)
            try:
                proc = await asyncio.create_subprocess_exec(
                    ollama_bin,
                    "serve",
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.PIPE,
                    start_new_session=True,
                )
            except Exception as exc:  # noqa: BLE001
                self._states["ollama"] = ServiceRuntimeState(
                    state="error",
                    last_error=f"Failed to launch ollama serve: {exc}",
                )
                return

            for _ in range(30):
                await asyncio.sleep(0.5)
                if await _probe_http(ollama_url, "/"):
                    if proc.returncode is None:
                        self._owned_ollama_proc = proc
                    self._states["ollama"] = ServiceRuntimeState(state="online", last_error=None)
                    return

                if proc.returncode is not None:
                    # Check once more in case systemd started Ollama concurrently
                    if await _probe_http(ollama_url, "/"):
                        self._states["ollama"] = ServiceRuntimeState(state="online", last_error=None)
                        return
                    stderr_bytes = await proc.stderr.read() if proc.stderr else b""
                    err_text = stderr_bytes.decode("utf-8", errors="replace").strip()
                    short_err = err_text.splitlines()[-1] if err_text else f"exited with code {proc.returncode}"
                    self._states["ollama"] = ServiceRuntimeState(
                        state="error",
                        last_error=f"ollama serve failed: {short_err}",
                    )
                    return

            self._owned_ollama_proc = proc
            self._states["ollama"] = ServiceRuntimeState(
                state="error",
                last_error="Timed out waiting for Ollama on :11434",
            )

    async def ensure_qdrant_started(self) -> None:
        """Ensure Qdrant is ready (immediately online in memory mode, or via Docker in server mode)."""
        async with self._locks["qdrant"]:
            if resolve_qdrant_mode() == "memory":
                self._states["qdrant"] = ServiceRuntimeState(state="online", last_error=None)
                return

            qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333").strip()
            if await _probe_http(qdrant_url, "/healthz"):
                self._states["qdrant"] = ServiceRuntimeState(state="online", last_error=None)
                return

            if not is_local_url(qdrant_url):
                self._states["qdrant"] = ServiceRuntimeState(
                    state="error",
                    last_error=f"Cannot auto-start remote Qdrant URL: {qdrant_url}",
                )
                return

            docker_bin = shutil.which("docker")
            if not docker_bin:
                self._states["qdrant"] = ServiceRuntimeState(
                    state="error",
                    last_error="docker binary not found in PATH",
                )
                return

            self._states["qdrant"] = ServiceRuntimeState(state="starting", last_error=None)

            # Prefer starting existing container, then fallback to docker compose up -d qdrant
            proc = await asyncio.create_subprocess_exec(
                docker_bin,
                "start",
                "deepsearch-qdrant",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _, stderr_start = await proc.communicate()

            if proc.returncode != 0:
                compose_file = self.project_root / "docker-compose.yml"
                if not compose_file.is_file():
                    err = stderr_start.decode("utf-8", errors="replace").strip() or "docker-compose.yml not found"
                    self._states["qdrant"] = ServiceRuntimeState(state="error", last_error=err)
                    return

                compose_proc = await asyncio.create_subprocess_exec(
                    docker_bin,
                    "compose",
                    "up",
                    "-d",
                    "qdrant",
                    cwd=str(self.project_root),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                _, stderr_compose = await compose_proc.communicate()
                if compose_proc.returncode != 0:
                    err_text = stderr_compose.decode("utf-8", errors="replace").strip()
                    short_err = err_text.splitlines()[-1] if err_text else f"docker compose exited {compose_proc.returncode}"
                    self._states["qdrant"] = ServiceRuntimeState(
                        state="error",
                        last_error=short_err,
                    )
                    return

            self._owned_qdrant_container = True
            for _ in range(40):
                await asyncio.sleep(0.5)
                if await _probe_http(qdrant_url, "/healthz"):
                    self._states["qdrant"] = ServiceRuntimeState(state="online", last_error=None)
                    return

            self._states["qdrant"] = ServiceRuntimeState(
                state="error",
                last_error="Timed out waiting for Qdrant on :6333",
            )

    async def ensure_phoenix_started(self, force_enable: bool = False) -> None:
        """Start embedded Arize Phoenix telemetry in a worker thread without blocking FastAPI."""
        async with self._locks["phoenix"]:
            telemetry = get_telemetry_manager()
            if force_enable:
                telemetry.enabled = True
            if not telemetry.enabled:
                self._states["phoenix"] = ServiceRuntimeState(state="idle", last_error=None)
                return
            if telemetry.is_active:
                self._states["phoenix"] = ServiceRuntimeState(state="online", last_error=None)
                return

            self._states["phoenix"] = ServiceRuntimeState(state="starting", last_error=None)
            try:
                await asyncio.to_thread(telemetry.start)
                if telemetry.is_active:
                    self._owned_phoenix = telemetry.is_owned_embedded
                    self._states["phoenix"] = ServiceRuntimeState(state="online", last_error=None)
                else:
                    self._states["phoenix"] = ServiceRuntimeState(
                        state="error",
                        last_error=telemetry.last_error or "Arize Phoenix did not become active",
                    )
            except Exception as exc:  # noqa: BLE001
                self._states["phoenix"] = ServiceRuntimeState(
                    state="error",
                    last_error=f"Phoenix startup error: {exc}",
                )

    async def trigger_start(self, name: ServiceName) -> ServiceRuntimeState:
        """Explicit user-triggered start/retry for a single service."""
        if name == "phoenix":
            existing_task = self._tasks.get("phoenix")
            if existing_task is not None and not existing_task.done():
                return self._states["phoenix"]
            self._states["phoenix"] = ServiceRuntimeState(state="starting", last_error=None)
            self._tasks["phoenix"] = asyncio.create_task(
                self.ensure_phoenix_started(force_enable=True),
                name="start-phoenix",
            )
            return self._states["phoenix"]
        return self.start_service_background(name)

    async def shutdown(self) -> None:
        """Stop background tasks and any services spawned by this session."""
        for task in list(self._tasks.values()):
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        self._tasks.clear()

        if self._owned_ollama_proc is not None and self._owned_ollama_proc.returncode is None:
            logger.info("Stopping session-owned Ollama process (pid=%s)", self._owned_ollama_proc.pid)
            with contextlib.suppress(ProcessLookupError):
                self._owned_ollama_proc.terminate()
            try:
                await asyncio.wait_for(self._owned_ollama_proc.wait(), timeout=3.0)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    self._owned_ollama_proc.kill()
            self._owned_ollama_proc = None

        if self._owned_qdrant_container:
            docker_bin = shutil.which("docker")
            if docker_bin:
                logger.info("Stopping session-owned Qdrant container (deepsearch-qdrant)")
                with contextlib.suppress(Exception):
                    stop_proc = await asyncio.create_subprocess_exec(
                        docker_bin,
                        "stop",
                        "deepsearch-qdrant",
                        stdout=asyncio.subprocess.DEVNULL,
                        stderr=asyncio.subprocess.DEVNULL,
                    )
                    await asyncio.wait_for(stop_proc.wait(), timeout=10.0)
            self._owned_qdrant_container = False

        telemetry = get_telemetry_manager()
        if self._owned_phoenix and telemetry.is_owned_embedded:
            await asyncio.to_thread(telemetry.stop)
            self._owned_phoenix = False
        elif telemetry.is_active:
            await asyncio.to_thread(telemetry.force_flush)


_service_manager: ServiceManager | None = None


def get_service_manager() -> ServiceManager:
    """Return the singleton ServiceManager instance."""
    global _service_manager
    if _service_manager is None:
        _service_manager = ServiceManager()
    return _service_manager
