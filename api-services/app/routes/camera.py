from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from app.schemas.camera import CameraConnectRequest, CameraConnectResponse, CameraDisconnectResponse
from app.services.camera_manager import CameraManagerError, wait_for_camera_connected

router = APIRouter(tags=["camera"])


@router.post("/api/camera/connect", response_model=CameraConnectResponse)
async def connect_camera(request: Request, body: CameraConnectRequest) -> CameraConnectResponse:
    camera_url = body.camera_url.strip()
    if not camera_url:
        raise HTTPException(status_code=400, detail="camera_url must not be blank")

    camera_manager = request.app.state.camera_manager
    live_state = request.app.state.live_state
    api_cfg = request.app.state.api_cfg

    try:
        camera_manager.connect(camera_url)
    except CameraManagerError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    connected = await wait_for_camera_connected(
        live_state,
        camera_url,
        timeout_seconds=api_cfg["camera_connect_wait_seconds"],
        poll_interval_seconds=api_cfg["camera_connect_poll_seconds"],
    )
    return CameraConnectResponse(
        camera_url=camera_url,
        camera_connected=connected,
        message="Connected" if connected else "Still connecting — camera not responding yet",
    )


@router.post("/api/camera/disconnect", response_model=CameraDisconnectResponse)
def disconnect_camera(request: Request) -> CameraDisconnectResponse:
    request.app.state.camera_manager.disconnect()
    return CameraDisconnectResponse(camera_connected=False, message="Disconnected")
