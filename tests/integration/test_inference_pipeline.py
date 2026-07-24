"""Phase 4 gate check: the real promoted model runs end to end through the image path,
and the video/webcam/stream loop wiring (predictor -> compliance state machine ->
evidence) produces the right files and event counts. The wiring test uses a stub
predictor (fixed canned detections) rather than the real model, since a synthetic frame
has no person in it -- real-weights coverage is the image test below; the loop mechanics
are what this test is checking, not detection accuracy (that's Phase 3's job)."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from ml.inference.image import run_on_image
from ml.inference.predictor import Detection, Predictor
from ml.inference.video import run_stream
from ml.postprocessing.compliance_state import ComplianceStateMachine
from scripts.utilities.config import load_config

MODEL_WEIGHTS = Path("ml/models/best.pt")
pytestmark = pytest.mark.skipif(not MODEL_WEIGHTS.exists(), reason="no promoted model at ml/models/best.pt")


def make_frame(path, size=(256, 256)):
    frame = np.full((size[1], size[0], 3), (40, 60, 80), dtype=np.uint8)
    cv2.rectangle(frame, (60, 40), (180, 220), (200, 180, 30), -1)
    cv2.imwrite(str(path), frame)
    return path


class StubPredictor:
    """Returns a scripted sequence of detections, one list per call, so the state
    machine's grace-period/cooldown wiring can be exercised deterministically."""

    def __init__(self, detections_by_frame: list[list[Detection]]):
        self._detections_by_frame = detections_by_frame
        self._i = 0

    def predict(self, frame):
        result = self._detections_by_frame[min(self._i, len(self._detections_by_frame) - 1)]
        self._i += 1
        return result


def _no_helmet():
    return Detection(box=(10, 10, 50, 50), class_id=1, class_name="no_helmet", confidence=0.9)


def test_real_model_loads_from_config_and_predicts(tmp_path):
    cfg = load_config("inference")
    predictor = Predictor.from_config(cfg)
    frame = cv2.imread(str(make_frame(tmp_path / "frame.jpg")))

    detections = predictor.predict(frame)

    assert isinstance(detections, list)
    for det in detections:
        assert isinstance(det, Detection)
        assert det.class_name in ("helmet", "no_helmet")


def test_run_on_image_writes_annotated_output(tmp_path):
    cfg = load_config("inference")
    predictor = Predictor.from_config(cfg)
    image_path = make_frame(tmp_path / "frame.jpg")

    output_path, detections = run_on_image(predictor, image_path, tmp_path / "out")

    assert output_path.exists()
    assert isinstance(detections, list)


def test_run_stream_wires_state_machine_and_evidence(tmp_path):
    video_path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
    for _ in range(5):
        writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()

    # Frame 0: no_helmet appears (event 1). Frames 1-4: stays visible (no duplicate).
    predictor = StubPredictor([[_no_helmet()]] * 5)
    state_machine = ComplianceStateMachine(grace_frames=15, cooldown_seconds=0)
    evidence_dir = tmp_path / "evidence"
    output_video = tmp_path / "annotated.mp4"

    stats = run_stream(
        predictor, str(video_path),
        output_video_path=output_video,
        state_machine=state_machine,
        evidence_dir=evidence_dir,
    )

    assert stats.frames_processed == 5
    assert stats.events_emitted == 1
    assert output_video.exists()
    assert (evidence_dir / "event_0001_annotated.jpg").exists()
    assert (evidence_dir / "event_0001_original.jpg").exists()
