"""Coverage for scripts.evaluation.promote_model's OpenVINO export step -- the older
weight-copy/metadata-writing behavior predates this and has no existing test harness
(promote_model.py is a manual once-per-round CLI, exercised for real against
Colab-trained checkpoints); this only covers the export_openvino() addition, with the
real (~90s) ultralytics export call mocked out."""
from unittest.mock import MagicMock, patch

from scripts.evaluation.promote_model import export_openvino


def test_export_openvino_removes_stale_dir_and_calls_ultralytics_export(tmp_path):
    models_dir = tmp_path
    (models_dir / "best.pt").write_bytes(b"fake-weights")
    stale_dir = models_dir / "best_openvino_model"
    stale_dir.mkdir()
    (stale_dir / "old.xml").write_text("stale export from a previous round")

    fake_model = MagicMock()
    fake_model.export.return_value = str(stale_dir)

    with patch("ultralytics.YOLO", return_value=fake_model) as mock_yolo:
        result = export_openvino(models_dir, img_size=640)

    mock_yolo.assert_called_once_with(str(models_dir / "best.pt"))
    fake_model.export.assert_called_once_with(format="openvino", imgsz=640, dynamic=False, half=False)
    assert result == str(stale_dir)
    # The stale export must be wiped before a fresh one is attempted, so a failed/aborted
    # export can never leave a previous round's IR silently masquerading as current.
    assert not stale_dir.exists()


def test_export_openvino_with_no_prior_export(tmp_path):
    models_dir = tmp_path
    (models_dir / "best.pt").write_bytes(b"fake-weights")

    fake_model = MagicMock()
    fake_model.export.return_value = str(models_dir / "best_openvino_model")

    with patch("ultralytics.YOLO", return_value=fake_model):
        result = export_openvino(models_dir, img_size=640)

    assert result == str(models_dir / "best_openvino_model")
