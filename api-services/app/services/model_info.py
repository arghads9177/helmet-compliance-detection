"""Reads the promoted model's version/status for `/api/health` and `LiveState`, instead
of hardcoding it -- `artifacts/experiment_results/<round>/metadata.json` is written by
`scripts/evaluation/promote_model.py` at the same time `ml/models/best.pt` is copied, so
the metadata file with the newest mtime is the one describing the currently blessed
model."""
from __future__ import annotations

import json
from pathlib import Path


def read_promoted_model_metadata(experiment_results_dir: Path) -> dict | None:
    candidates = sorted(
        experiment_results_dir.glob("*/metadata.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        return None
    return json.loads(candidates[0].read_text())
