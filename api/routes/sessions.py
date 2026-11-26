"""Persisted research session history routes."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from api.session_store import SessionRecord, SessionStore, SessionSummary, get_session_store

router = APIRouter(prefix="/api/sessions", tags=["sessions"])


@router.get("", response_model=list[SessionSummary])
async def list_research_sessions(
    store: Annotated[SessionStore, Depends(get_session_store)],
) -> list[SessionSummary]:
    """List persisted research sessions sorted newest-first."""
    return store.list_sessions()


@router.get("/{session_id}", response_model=SessionRecord)
async def get_research_session(
    session_id: str,
    store: Annotated[SessionStore, Depends(get_session_store)],
) -> SessionRecord:
    """Retrieve a full saved research dossier by session_id."""
    try:
        record = store.get_session(session_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if record is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
    return record


@router.delete("/{session_id}")
async def delete_research_session(
    session_id: str,
    store: Annotated[SessionStore, Depends(get_session_store)],
) -> dict[str, bool | str]:
    """Delete a saved research dossier."""
    try:
        deleted = store.delete_session(session_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not deleted:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
    return {"deleted": True, "session_id": session_id}
