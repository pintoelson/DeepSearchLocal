"""Tests for non-blocking ServiceManager lifecycle, /api/services, and /health state overlays."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from api.main import create_app, resolve_cors_origins
from api.service_manager import (
    ServiceManager,
    ServiceRuntimeState,
    get_service_manager,
    is_local_url,
)


def test_is_local_url():
    assert is_local_url("http://localhost:11434") is True
    assert is_local_url("http://127.0.0.1:6333") is True
    assert is_local_url("http://[::1]:11434") is True
    assert is_local_url("https://api.example.com") is False


@pytest.mark.asyncio
async def test_already_online_services_are_not_owned_or_stopped(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("QDRANT_MODE", "server")
    manager = ServiceManager()
    with patch("api.service_manager._probe_http", new=AsyncMock(return_value=True)), \
         patch("api.service_manager.asyncio.create_subprocess_exec") as mock_exec:
        await manager.ensure_ollama_started()
        await manager.ensure_qdrant_started()

        assert manager.get_state("ollama").state == "online"
        assert manager.get_state("qdrant").state == "online"
        mock_exec.assert_not_called()

        await manager.shutdown()
        mock_exec.assert_not_called()


@pytest.mark.asyncio
async def test_qdrant_memory_mode_skips_docker_and_marks_online(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("QDRANT_MODE", raising=False)
    manager = ServiceManager()
    with patch("api.service_manager.asyncio.create_subprocess_exec") as mock_exec, \
         patch("api.service_manager._probe_http", new=AsyncMock(return_value=False)) as mock_probe:
        await manager.ensure_qdrant_started()
        assert manager.get_state("qdrant").state == "online"
        mock_exec.assert_not_called()
        mock_probe.assert_not_called()


@pytest.mark.asyncio
async def test_remote_url_blocked_from_local_spawn(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "https://remote-gpu.example.com:11434")
    manager = ServiceManager()
    with patch("api.service_manager._probe_http", new=AsyncMock(return_value=False)):
        await manager.ensure_ollama_started()
        st = manager.get_state("ollama")
        assert st.state == "error"
        assert "remote" in (st.last_error or "").lower()


@pytest.mark.asyncio
async def test_shutdown_stops_owned_ollama_and_qdrant():
    manager = ServiceManager()

    fake_ollama = MagicMock()
    fake_ollama.returncode = None
    fake_ollama.pid = 42424
    fake_ollama.terminate = MagicMock()
    fake_ollama.wait = AsyncMock(return_value=0)
    manager._owned_ollama_proc = fake_ollama
    manager._owned_qdrant_container = True

    fake_stop_proc = MagicMock()
    fake_stop_proc.wait = AsyncMock(return_value=0)

    with patch("api.service_manager.shutil.which", return_value="/usr/bin/docker"), \
         patch(
             "api.service_manager.asyncio.create_subprocess_exec",
             new=AsyncMock(return_value=fake_stop_proc),
         ) as mock_exec, \
         patch("api.service_manager.get_telemetry_manager") as mock_tel:
        mock_tel.return_value.is_active = False
        await manager.shutdown()

        fake_ollama.terminate.assert_called_once()
        mock_exec.assert_called_once()
        args = mock_exec.call_args[0]
        assert args[:3] == ("/usr/bin/docker", "stop", "deepsearch-qdrant")
        assert manager._owned_ollama_proc is None
        assert manager._owned_qdrant_container is False


@pytest.mark.asyncio
async def test_services_start_route_and_health_overlay(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("QDRANT_MODE", "server")
    app = create_app()
    fake_manager = MagicMock(spec=ServiceManager)
    fake_manager.trigger_start = AsyncMock(
        return_value=ServiceRuntimeState(state="starting", last_error=None)
    )
    fake_manager.get_state = MagicMock(
        side_effect=lambda name: (
            ServiceRuntimeState(state="starting")
            if name == "ollama"
            else ServiceRuntimeState(state="error", last_error="Docker daemon stopped")
            if name == "qdrant"
            else ServiceRuntimeState(state="idle")
        )
    )

    app.dependency_overrides[get_service_manager] = lambda: fake_manager

    async def mock_probe_offline(base_url: str, path: str = "/"):
        return {"status": "offline", "url": base_url}

    with patch("api.main._probe_service", side_effect=mock_probe_offline), \
         patch("api.main.get_service_manager", return_value=fake_manager):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            resp = await client.post("/api/services/ollama/start")
            assert resp.status_code == 200
            assert resp.json()["status"] == "starting"

            bad = await client.post("/api/services/unknown/start")
            assert bad.status_code == 422

            health_resp = await client.get("/health")
            assert health_resp.status_code == 200
            deps = health_resp.json()["dependencies"]
            assert deps["ollama"]["status"] == "starting"
            assert deps["qdrant"]["status"] == "error"
            assert "Docker daemon stopped" in deps["qdrant"]["detail"]
            assert deps["telemetry"]["status"] == "offline"


@pytest.mark.asyncio
async def test_health_probes_phoenix_reachability():
    app = create_app()
    fake_manager = MagicMock(spec=ServiceManager)
    fake_manager.get_state = MagicMock(return_value=ServiceRuntimeState(state="idle"))

    fake_telemetry = MagicMock()
    fake_telemetry.enabled = True
    fake_telemetry.is_active = True
    fake_telemetry.base_url = "http://127.0.0.1:6006"
    fake_telemetry.last_error = None
    fake_telemetry.get_trace_url = MagicMock(return_value="http://127.0.0.1:6006/")

    async def mock_probe_unreachable(base_url: str, path: str = "/"):
        return {"status": "offline", "url": base_url}

    with patch("api.main._probe_service", side_effect=mock_probe_unreachable), \
         patch("api.main.get_service_manager", return_value=fake_manager), \
         patch("api.main.get_telemetry_manager", return_value=fake_telemetry):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            health_resp = await client.get("/health")
            assert health_resp.status_code == 200
            tel = health_resp.json()["dependencies"]["telemetry"]
            assert tel["status"] == "offline"


@pytest.mark.asyncio
async def test_cors_origins_env_and_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("CORS_ORIGINS", raising=False)
    assert resolve_cors_origins() == ["*"]

    monkeypatch.setenv("CORS_ORIGINS", "http://localhost:3000, http://127.0.0.1:3000")
    assert resolve_cors_origins() == ["http://localhost:3000", "http://127.0.0.1:3000"]

    app = create_app()
    fake_manager = MagicMock(spec=ServiceManager)
    fake_manager.get_state = MagicMock(return_value=ServiceRuntimeState(state="idle"))

    async def mock_probe_ok(base_url: str, path: str = "/"):
        return {"status": "online", "url": base_url}

    with patch("api.main._probe_service", side_effect=mock_probe_ok), \
         patch("api.main.get_service_manager", return_value=fake_manager):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            allowed = await client.get("/health", headers={"Origin": "http://127.0.0.1:3000"})
            assert allowed.headers.get("access-control-allow-origin") == "http://127.0.0.1:3000"

            disallowed = await client.get("/health", headers={"Origin": "https://evil.example.com"})
            assert "access-control-allow-origin" not in disallowed.headers
