"""Spec Gap #1: `/api/stream` isn't in the original FR-10 list, but §9 requires a live
annotated view and the model runs server-side -- so the annotated frames the worker
writes into `LiveState` have to reach the browser somehow. This yields the latest
annotated JPEG as a `multipart/x-mixed-replace` MJPEG feed; the browser just displays it,
no client-side detection involved.
"""
from __future__ import annotations

import time
from collections.abc import Iterator

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

router = APIRouter(tags=["stream"])

BOUNDARY = "frame"
POLL_INTERVAL_SECONDS = 0.05


def _mjpeg_frames(live_state) -> Iterator[bytes]:
    while True:
        frame = live_state.latest_frame()
        if frame is not None:
            yield (
                b"--" + BOUNDARY.encode() + b"\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            )
        time.sleep(POLL_INTERVAL_SECONDS)


@router.get("/api/stream")
def stream(request: Request) -> StreamingResponse:
    live_state = request.app.state.live_state
    return StreamingResponse(
        _mjpeg_frames(live_state),
        media_type=f"multipart/x-mixed-replace; boundary={BOUNDARY}",
    )
