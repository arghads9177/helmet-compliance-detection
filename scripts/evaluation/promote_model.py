"""Promote a training round's checkpoint to the "currently blessed" model
(`ml/models/best.pt`, read by `configs/inference.yaml` and everything downstream) and
write its `artifacts/experiment_results/round<N>/metadata.json` record.

Round-independent by design: the only thing that changes between Round 1 and Round 2 is
`--round`. Re-running this script for Round 2 overwrites `ml/models/best.pt` with the new
weights and writes a *new* `artifacts/experiment_results/round2/metadata.json` alongside
the Round 1 one (never overwritten) -- no code or config edits needed.

Usage:
    uv run python -m scripts.evaluation.promote_model --round 1 \
        --status provisional \
        --notes "Pipeline-validation round; no mobile-recording data yet."
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from ml.evaluation.metadata import build_metadata, write_metadata
from ml.evaluation.targets import check_targets
from scripts.utilities.config import load_config
from scripts.utilities.logging_setup import setup_logging

logger = logging.getLogger(__name__)


def git_commit() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def copy_weights(checkpoint_dir: Path, models_dir: Path) -> list[str]:
    models_dir.mkdir(parents=True, exist_ok=True)
    exports = []
    for filename in ("best.pt", "last.pt", "best.onnx"):
        src = checkpoint_dir / filename
        if not src.exists():
            continue
        dest_name = "best.onnx" if filename == "best.onnx" else filename
        dest = models_dir / dest_name
        shutil.copy2(src, dest)
        exports.append(str(dest))
        logger.info("Copied %s -> %s", src, dest)
    return exports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--status", choices=["provisional", "final"], default="provisional")
    parser.add_argument("--notes", type=str, required=True)
    parser.add_argument(
        "--dataset-info", type=Path, default=Path("data/metadata/dataset_info.json")
    )
    args = parser.parse_args()

    setup_logging()
    cfg = load_config("evaluation")
    round_name = f"round{args.round}"
    checkpoint_dir = args.checkpoint_dir or Path(cfg["checkpoints_dir"]) / round_name
    models_dir = Path(cfg["models_dir"])
    experiment_results_dir = Path(cfg["experiment_results_dir"])

    if not (checkpoint_dir / "best.pt").exists():
        logger.error("No best.pt in %s -- nothing to promote.", checkpoint_dir)
        raise SystemExit(1)

    test_metrics_path = checkpoint_dir / "test_metrics.json"
    test_metrics = json.loads(test_metrics_path.read_text())
    targets_report = check_targets(test_metrics, cfg["targets"])
    if targets_report.all_met:
        logger.info("All PRD §2 targets met.")
    else:
        logger.warning(
            "Unmet targets (recorded in metadata.json, not hidden): %s",
            [c.name for c in targets_report.unmet],
        )

    exports = copy_weights(checkpoint_dir, models_dir)
    training_date = datetime.fromtimestamp(
        (checkpoint_dir / "best.pt").stat().st_mtime, tz=timezone.utc
    ).strftime("%Y-%m-%d")

    metadata = build_metadata(
        checkpoint_dir=checkpoint_dir,
        dataset_info_path=args.dataset_info,
        round_name=round_name,
        status=args.status,
        git_commit=git_commit(),
        exports=exports,
        notes=args.notes,
        training_date=training_date,
        targets_report=targets_report,
    )
    out_path = write_metadata(metadata, experiment_results_dir, round_name)
    logger.info(
        "Promoted %s (status=%s) -> %s; metadata at %s",
        round_name, args.status, models_dir / "best.pt", out_path,
    )


if __name__ == "__main__":
    main()
