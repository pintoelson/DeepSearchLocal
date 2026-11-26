"""Routes for manually starting or retrying local infrastructure services."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from api.service_manager import ServiceManager, ServiceName, get_service_manager

router = APIRouter(prefix="/api/services", tags=["services"])


@router.post("/{service}/start")
async def start_service(
    service: ServiceName,
    manager: Annotated[ServiceManager, Depends(get_service_manager)],
) -> dict[str, str | None]:
    """Trigger non-blocking startup for Ollama, Qdrant, or Arize Phoenix."""
    runtime_state = await manager.trigger_start(service)
    return {
        "service": service,
        "status": runtime_state.state,
        "detail": runtime_state.last_error,
    }
