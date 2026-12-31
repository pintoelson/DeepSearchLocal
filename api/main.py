"""FastAPI entrypoint and application factory."""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

load_dotenv()

from api.routes.models import router as models_router
from api.routes.research import router as research_router
from api.routes.services import router as services_router
from api.routes.sessions import router as sessions_router
from api.service_manager import ServiceName, get_service_manager
from rag.vector_store import resolve_qdrant_mode
from telemetry.manager import get_telemetry_manager


async def _probe_service(base_url: str, path: str = "/") -> dict[str, str]:
    """Asynchronously probe external service reachability with short timeout."""
    target_url = f"{base_url.rstrip('/')}{path}"
    try:
        async with httpx.AsyncClient(timeout=1.5) as client:
            response = await client.get(target_url)
            if response.status_code < 500:
                return {"status": "online", "url": base_url}
            return {"status": "degraded", "url": base_url}
    except Exception:  # noqa: BLE001
        return {"status": "offline", "url": base_url}


def _merge_service_status(
    probe_result: dict[str, str],
    service_name: ServiceName,
) -> dict[str, Any]:
    """Overlay non-blocking ServiceManager transitional states when probe is offline."""
    merged: dict[str, Any] = dict(probe_result)
    if merged.get("status") != "online":
        runtime = get_service_manager().get_state(service_name)
        if runtime.state in ("starting", "error"):
            merged["status"] = runtime.state
            if runtime.last_error:
                merged["detail"] = runtime.last_error
    return merged


def resolve_cors_origins() -> list[str]:
    """Parse comma-separated CORS_ORIGINS environment override, defaulting to ['*']."""
    raw = os.getenv("CORS_ORIGINS", "*").strip()
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return origins or ["*"]


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Start Ollama, Qdrant, and Arize Phoenix asynchronously without blocking API startup
        service_manager = get_service_manager()
        service_manager.start_all_background()
        yield
        # Gracefully stop session-owned services and telemetry on shutdown
        await service_manager.shutdown()

    app = FastAPI(
        title="DeepSearch-Local API",
        description="Local-first autonomous deep research agent API",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolve_cors_origins(),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register API route modules
    app.include_router(research_router)
    app.include_router(models_router)
    app.include_router(sessions_router)
    app.include_router(services_router)

    @app.get("/health")
    async def health_check() -> dict[str, Any]:
        ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
        qdrant_mode = resolve_qdrant_mode()
        telemetry = get_telemetry_manager()

        ollama_check = _probe_service(ollama_url, "/")
        phoenix_check = _probe_service(telemetry.base_url, "/")

        if qdrant_mode == "memory":
            ollama_status, phoenix_probe = await asyncio.gather(
                ollama_check,
                phoenix_check,
            )
            qdrant_payload: dict[str, Any] = {
                "status": "online",
                "url": "memory://",
                "mode": "memory",
            }
        else:
            qdrant_check = _probe_service(qdrant_url, "/healthz")
            ollama_status, qdrant_status, phoenix_probe = await asyncio.gather(
                ollama_check,
                qdrant_check,
                phoenix_check,
            )
            qdrant_payload = _merge_service_status(qdrant_status, "qdrant")
            qdrant_payload["mode"] = "server"
        phoenix_runtime = get_service_manager().get_state("phoenix")
        phoenix_reachable = phoenix_probe.get("status") == "online"

        if not telemetry.enabled:
            phoenix_status = "disabled"
        elif phoenix_reachable:
            phoenix_status = "online"
        elif phoenix_runtime.state in ("starting", "error"):
            phoenix_status = phoenix_runtime.state
        else:
            phoenix_status = "offline"

        if phoenix_status == "online":
            phoenix_url = await asyncio.to_thread(telemetry.get_trace_url)
        else:
            phoenix_url = telemetry.get_trace_url(resolve_remote=False)

        phoenix_payload: dict[str, Any] = {
            "provider": "arize-phoenix",
            "status": phoenix_status,
            "url": phoenix_url,
        }
        if phoenix_status == "error" and phoenix_runtime.last_error:
            phoenix_payload["detail"] = phoenix_runtime.last_error
        elif phoenix_status == "offline" and telemetry.last_error:
            phoenix_payload["detail"] = telemetry.last_error

        return {
            "status": "ok",
            "service": "deepsearch-local-api",
            "dependencies": {
                "ollama": _merge_service_status(ollama_status, "ollama"),
                "qdrant": qdrant_payload,
                "telemetry": phoenix_payload,
            },
        }

    if os.getenv("SERVE_STATIC_WEB", "false").lower() in ("true", "1", "yes"):
        static_dir = Path("web/out")
        if static_dir.is_dir():
            app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="web-static")

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
