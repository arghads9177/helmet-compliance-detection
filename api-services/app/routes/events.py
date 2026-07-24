from pathlib import Path

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse

from app.schemas.events import EventListResponse, EventResponse

router = APIRouter(tags=["events"])


@router.get("/api/events", response_model=EventListResponse)
def list_events(
    request: Request,
    limit: int | None = Query(default=None, ge=1),
    offset: int = Query(default=0, ge=0),
) -> EventListResponse:
    api_cfg = request.app.state.api_cfg
    page_size = min(limit or api_cfg["pagination_default_page_size"], api_cfg["pagination_max_page_size"])
    event_store = request.app.state.event_store
    records = event_store.list_events(limit=page_size, offset=offset)
    return EventListResponse(
        events=[EventResponse(**r.to_dict()) for r in records],
        limit=page_size,
        offset=offset,
    )


@router.get("/api/events/{event_id}", response_model=EventResponse)
def get_event(request: Request, event_id: str) -> EventResponse:
    event_store = request.app.state.event_store
    record = event_store.get_event(event_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"No such event: {event_id}")
    return EventResponse(**record.to_dict())


@router.get("/api/events/{event_id}/snapshot")
def get_event_snapshot(request: Request, event_id: str) -> FileResponse:
    event_store = request.app.state.event_store
    record = event_store.get_event(event_id)
    if record is None or not record.snapshot:
        raise HTTPException(status_code=404, detail=f"No snapshot for event: {event_id}")
    snapshot_path = Path(record.snapshot)
    if not snapshot_path.exists():
        raise HTTPException(status_code=404, detail=f"Snapshot file missing: {snapshot_path}")
    return FileResponse(snapshot_path)
