from fastapi import APIRouter, Request

from app.schemas.status import StatusResponse

router = APIRouter(tags=["status"])


@router.get("/api/status", response_model=StatusResponse)
def get_status(request: Request) -> StatusResponse:
    live_state = request.app.state.live_state
    return StatusResponse(**live_state.snapshot())
