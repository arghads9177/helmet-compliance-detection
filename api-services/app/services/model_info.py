"""Reads the promoted model's version/status for `/api/health` and `LiveState`, instead
of hardcoding it -- `artifacts/experiment_results/<round>/metadata.json` is written by
`scripts/evaluation/promote_model.py` at the same time `ml/models/best.pt` is copied, so
the metadata file with the newest mtime is the one describing the currently blessed
model. Delegates to `ml.evaluation.metadata`, the shared library this and any other
consumer (e.g. test fixtures needing to know which dataset the current model matches)
import from."""
from __future__ import annotations

from pathlib import Path

from ml.evaluation.metadata import find_latest_metadata


def read_promoted_model_metadata(experiment_results_dir: Path) -> dict | None:
    return find_latest_metadata(experiment_results_dir)
