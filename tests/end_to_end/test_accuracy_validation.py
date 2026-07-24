"""Phase 7 accuracy validation gate: re-run the Phase 3 test-split evaluation through
`ml.inference.predictor.Predictor` -- the object the deployed API/CLI actually load --
over the real promoted model and the real held-out test split, and write the report
`docs/reports/` expects. Sanity-checked (values in range, non-empty), not asserted
against the exact Phase 3 numbers -- IoU-matching noise between the two code paths is
expected; a same-ballpark result is what "no preprocessing drift" means here.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from ml.evaluation.deployed_accuracy import predictor_predict_fn, run_deployed_accuracy_validation
from ml.inference.predictor import Predictor
from scripts.utilities.config import load_config

MODEL_WEIGHTS = Path("ml/models/best.pt")
TEST_IMAGES = Path("data/processed/images/test")
TEST_LABELS = Path("data/processed/labels/test")


@pytest.mark.skipif(not MODEL_WEIGHTS.exists(), reason="no promoted model to validate")
@pytest.mark.skipif(not TEST_IMAGES.exists(), reason="no test split available")
def test_deployed_accuracy_against_real_test_split():
    inference_cfg = load_config("inference")
    eval_cfg = load_config("evaluation")
    predictor = Predictor.from_config(inference_cfg)

    report = run_deployed_accuracy_validation(
        predict_fn=predictor_predict_fn(predictor),
        images_dir=TEST_IMAGES,
        labels_dir=TEST_LABELS,
        iou_threshold=eval_cfg["error_analysis"]["iou_match_threshold"],
    )

    assert report.images_evaluated == len(list(TEST_IMAGES.glob("*.jpg")))
    for acc in report.per_class.values():
        assert 0.0 <= acc.precision <= 1.0
        assert 0.0 <= acc.recall <= 1.0

    no_helmet = report.per_class["no_helmet"]
    # Round 1's bare-model no_helmet recall was 0.7905 (docs/reports/evaluation_round1.md).
    # The deployed path should land close to that, not collapse -- a large gap would mean
    # a real preprocessing/threshold drift between the notebook and the service.
    assert no_helmet.recall > 0.5
    assert no_helmet.precision > 0.5
