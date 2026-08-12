"""track_id defaults to None so predict() keeps every existing construction site
compiling; track() and reset_tracker() are exercised here against a fake ultralytics
model (no real weights file, no real forward pass) -- same "fake the IO/ML boundary"
approach as api-services/tests/test_camera.py's _FakePredictor."""
import numpy as np
import pytest
import ultralytics

from ml.inference.predictor import Predictor

FRAME = np.zeros((4, 4, 3), dtype=np.uint8)


class _Value:
    """Mimics a 0-d/1-item torch tensor's .item()."""

    def __init__(self, value):
        self._value = value

    def item(self):
        return self._value


class _Coords:
    """Mimics box.xyxy[0], a 1-d tensor's .tolist()."""

    def __init__(self, coords):
        self._coords = coords

    def tolist(self):
        return list(self._coords)


class _FakeBox:
    def __init__(self, x1, y1, x2, y2, class_id, confidence, track_id=None):
        self.cls = _Value(class_id)
        self.xyxy = [_Coords((x1, y1, x2, y2))]
        self.conf = _Value(confidence)
        self.id = _Value(track_id) if track_id is not None else None


class _FakeBoxes(list):
    """Mimics ultralytics' Boxes: iterating yields per-box objects, and `.id` is the
    whole-result attribute that is None when no box in the result has a confirmed track."""

    @property
    def id(self):
        if not self or any(box.id is None for box in self):
            return None
        return _Coords([box.id.item() for box in self])


class _FakeResult:
    def __init__(self, boxes, names):
        self.boxes = _FakeBoxes(boxes)
        self.names = names


class _FakeTracker:
    def __init__(self):
        self.reset_calls = 0

    def reset(self):
        self.reset_calls += 1


class _FakeUltralyticsPredictor:
    def __init__(self, trackers):
        self.trackers = trackers


class _FakeModel:
    def __init__(self, predict_result=None, track_result=None):
        self._predict_result = predict_result
        self._track_result = track_result
        self.predictor: object | None = None  # not built until first inference

    def predict(self, frame, **kwargs):
        return [self._predict_result]

    def track(self, frame, **kwargs):
        return [self._track_result]


NAMES = {0: "helmet", 1: "no_helmet"}


def _make_predictor(monkeypatch, model, tracker="bytetrack.yaml"):
    monkeypatch.setattr(ultralytics, "YOLO", lambda path: model)
    return Predictor(
        weights_path="fake_weights",
        conf_threshold=0.5,
        iou_threshold=0.5,
        img_size=640,
        tracker=tracker,
    )


def test_track_populates_track_id(monkeypatch):
    boxes = [
        _FakeBox(1, 2, 3, 4, class_id=1, confidence=0.9, track_id=7),
        _FakeBox(5, 6, 7, 8, class_id=0, confidence=0.8, track_id=3),
    ]
    model = _FakeModel(track_result=_FakeResult(boxes, NAMES))
    predictor = _make_predictor(monkeypatch, model)

    detections = predictor.track(FRAME)

    assert [d.track_id for d in detections] == [7, 3]
    assert detections[0].class_name == "no_helmet"
    assert detections[0].box == (1.0, 2.0, 3.0, 4.0)
    assert detections[1].class_name == "helmet"


def test_track_returns_empty_list_when_no_confirmed_tracks(monkeypatch):
    model = _FakeModel(track_result=_FakeResult([], NAMES))
    predictor = _make_predictor(monkeypatch, model)

    assert predictor.track(FRAME) == []


def test_track_does_not_raise_when_boxes_id_is_none(monkeypatch):
    unconfirmed_box = _FakeBox(1, 2, 3, 4, class_id=0, confidence=0.9, track_id=None)
    model = _FakeModel(track_result=_FakeResult([unconfirmed_box], NAMES))
    predictor = _make_predictor(monkeypatch, model)

    assert predictor.track(FRAME) == []


def test_reset_tracker_is_safe_before_first_inference(monkeypatch):
    model = _FakeModel()
    predictor = _make_predictor(monkeypatch, model)

    predictor.reset_tracker()  # model.predictor is still None -- must not raise


def test_reset_tracker_resets_every_tracker(monkeypatch):
    model = _FakeModel()
    predictor = _make_predictor(monkeypatch, model)
    trackers = [_FakeTracker(), _FakeTracker()]
    model.predictor = _FakeUltralyticsPredictor(trackers)

    predictor.reset_tracker()

    assert all(t.reset_calls == 1 for t in trackers)


def test_predict_output_unchanged_by_tracking_addition(monkeypatch):
    boxes = [_FakeBox(1, 2, 3, 4, class_id=1, confidence=0.9)]
    model = _FakeModel(predict_result=_FakeResult(boxes, NAMES))
    predictor = _make_predictor(monkeypatch, model)

    detections = predictor.predict(FRAME)

    assert len(detections) == 1
    assert detections[0].track_id is None
    assert detections[0].class_name == "no_helmet"
    assert detections[0].confidence == pytest.approx(0.9)


def test_from_config_reads_tracker_name(monkeypatch):
    model = _FakeModel()
    monkeypatch.setattr(ultralytics, "YOLO", lambda path: model)

    predictor = Predictor.from_config(
        {
            "model_weights": "ml/models/best_openvino_model",
            "conf_threshold": 0.5,
            "iou_threshold": 0.5,
            "img_size": 640,
            "tracking": {"tracker": "botsort.yaml"},
        }
    )

    assert predictor.tracker == "botsort.yaml"


def test_from_config_defaults_tracker_when_tracking_block_absent(monkeypatch):
    model = _FakeModel()
    monkeypatch.setattr(ultralytics, "YOLO", lambda path: model)

    predictor = Predictor.from_config(
        {
            "model_weights": "ml/models/best_openvino_model",
            "conf_threshold": 0.5,
            "iou_threshold": 0.5,
            "img_size": 640,
        }
    )

    assert predictor.tracker == "bytetrack.yaml"
