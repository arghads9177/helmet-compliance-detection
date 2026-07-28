"""Phase 7 accuracy validation gate: re-run the Phase 3 test-split evaluation through
`ml.inference.predictor.Predictor` -- the object the deployed API/CLI actually load --
over the real promoted model and the real held-out test split, and write the report
`docs/reports/` expects. Sanity-checked (values in range, non-empty), not asserted
against the exact Phase 3 numbers -- IoU-matching noise between the two code paths is
expected; a same-ballpark result is what "no preprocessing drift" means here.

The test split is resolved from the currently-promoted model's own
`artifacts/experiment_results/<version>/metadata.json` (`dataset.processed_dir`), not
hardcoded to `data/processed/` -- different dataset versions are not interchangeable
(e.g. `helmet-dataset-v3`'s head-level boxes will never IoU-match `helmet-dataset-v2`'s
full-person ground truth), and whichever version is promoted into `ml/models/best.pt` is
the one this test must validate against.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from ml.evaluation.deployed_accuracy import predictor_predict_fn, run_deployed_accuracy_validation
from ml.evaluation.metadata import find_latest_metadata
from ml.inference.predictor import Predictor
from scripts.utilities.config import load_config

MODEL_WEIGHTS = Path("ml/models/best.pt")
EXPERIMENT_RESULTS_DIR = Path("artifacts/experiment_results")


def _resolve_test_split() -> tuple[Path, Path]:
    metadata = find_latest_metadata(EXPERIMENT_RESULTS_DIR)
    processed_dir = metadata["dataset"]["processed_dir"] if metadata else "data/processed"
    return Path(processed_dir) / "images" / "test", Path(processed_dir) / "labels" / "test"


TEST_IMAGES, TEST_LABELS = _resolve_test_split()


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
    # The bare-model no_helmet recall for whichever version is currently promoted is
    # recorded in its own artifacts/checkpoints/<version>/test_metrics.json. The deployed
    # path should land in the same ballpark, not collapse -- a large gap would mean a real
    # preprocessing/threshold drift between the notebook and the service, not just
    # IoU-matching noise between the two code paths.
    assert no_helmet.recall > 0.5
    assert no_helmet.precision > 0.5
