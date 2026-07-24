"""`/api/stream` serves an intentionally infinite MJPEG generator, so it isn't safe to
drive through a full HTTP round-trip in a test (closing the connection early on a sync
generator run in FastAPI's threadpool can hang teardown). Instead: verify the generator
function directly (it's the only real logic) and that the route is registered and wired
to `LiveState`.
"""
from app.routes.stream import _mjpeg_frames


def test_mjpeg_frames_yields_latest_annotated_frame(client):
    live_state = client.app.state.live_state
    live_state.update_frame(
        annotated_jpeg=b"fake-jpeg-bytes",
        person_count=0,
        helmet_count=0,
        no_helmet_count=0,
        compliance_state="NO_VIOLATION",
        fps=10.0,
    )

    chunk = next(_mjpeg_frames(live_state))

    assert b"fake-jpeg-bytes" in chunk
    assert b"Content-Type: image/jpeg" in chunk


def test_stream_route_is_registered(client):
    assert "/api/stream" in client.app.openapi()["paths"]
