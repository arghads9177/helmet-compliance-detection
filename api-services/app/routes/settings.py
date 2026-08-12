from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from app.schemas.zone import PolygonSchema, ZoneSettingsRequest, ZoneSettingsResponse
from app.services.zone_settings_store import ZoneSettings
from ml.postprocessing.zone import Polygon, ZoneMode

router = APIRouter(tags=["settings"])


@router.get("/api/settings/zone", response_model=ZoneSettingsResponse)
def get_zone_settings(request: Request) -> ZoneSettingsResponse:
    store = request.app.state.zone_settings_store
    return _to_response(store.load(), request)


@router.put("/api/settings/zone", response_model=ZoneSettingsResponse)
def put_zone_settings(request: Request, body: ZoneSettingsRequest) -> ZoneSettingsResponse:
    store = request.app.state.zone_settings_store
    zone_runtime = request.app.state.zone_runtime

    mode = ZoneMode(body.mode)
    polygon = Polygon(name=body.polygon.name, points=body.polygon.points) if body.polygon else None

    try:
        saved = store.save(mode, polygon)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    zone_runtime.apply(saved.mode, saved.polygon)
    return _to_response(saved, request)


def _to_response(settings: ZoneSettings, request: Request) -> ZoneSettingsResponse:
    # frame_width/frame_height come from LiveState starting in a later phase (once the
    # worker records frame.shape); until then this always reports 0, which is exactly
    # the "camera never connected" case the editor already has to handle.
    live_state = request.app.state.live_state
    return ZoneSettingsResponse(
        mode=settings.mode.value,
        polygon=PolygonSchema(name=settings.polygon.name, points=settings.polygon.points) if settings.polygon else None,
        updated_at=settings.updated_at,
        frame_width=getattr(live_state, "frame_width", 0),
        frame_height=getattr(live_state, "frame_height", 0),
        config_error=settings.last_error,
    )
