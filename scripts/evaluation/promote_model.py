"""Promote a training round's checkpoint to the "currently blessed" model
(`ml/models/best.pt`, plus a regenerated `ml/models/best_openvino_model/` -- the faster
CPU runtime `configs/inference.yaml` actually points the Predictor at, see the comment
there) and write its `artifacts/experiment_results/round<N>/metadata.json` record.

Round-independent by design: the only thing that changes between Round 1 and Round 2 is
`--round`. Re-running this script for Round 2 overwrites `ml/models/best.pt` with the new
weights and writes a *new* `artifacts/experiment_results/round2/metadata.json` alongside
the Round 1 one (never overwritten) -- no code or config edits needed.

`--version` is the same idea for a non-round build like `helmet-dataset-v3` (head-level
re-annotation, not a training round -- see
`.claude/feature-specs/head-level-reannotation.md`): pass exactly one of `--round`/
`--version`. `api-services`' `model_info.read_promoted_model_metadata` already globs
`artifacts/experiment_results/*/metadata.json` by mtime, so a `v3/` directory name is
picked up identically to `round1/`/`round2/` with no API code changes.

Usage:
    uv run python -m scripts.evaluation.promote_model --round 1 \
        --status provisional \
        --notes "Pipeline-validation round; no mobile-recording data yet."

    uv run python -m scripts.evaluation.promote_model --version v3 \
        --status provisional \
        --dataset-info data/metadata/dataset_info_v3.json \
        --processed-dir data/processed_v3 \
        --notes "Head-level re-annotation; head-reliance gate passed (0% class-unchanged)."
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


def export_openvino(models_dir: Path, img_size: int) -> str:
    """Regenerates ml/models/best_openvino_model/ from the just-promoted best.pt, at the
    exact img_size configs/inference.yaml's Predictor will request. OpenVINO's static-
    shape export runs ~3x faster on CPU than loading best.pt directly (see the comment on
    model_weights in configs/inference.yaml) but only if its baked-in input shape matches
    every inference call, and it embeds this round's weights -- so it must be regenerated
    on every promotion, never left stale from a previous round."""
    from ultralytics import YOLO

    openvino_dir = models_dir / "best_openvino_model"
    if openvino_dir.exists():
        shutil.rmtree(openvino_dir)
    model = YOLO(str(models_dir / "best.pt"))
    exported = model.export(format="openvino", imgsz=img_size, dynamic=False, half=False)
    logger.info("Exported OpenVINO IR for CPU inference -> %s", exported)
    return str(exported)


def copy_weights(checkpoint_dir: Path, models_dir: Path) -> list[str]:
    models_dir.mkdir(parents=True, exist_ok=True)
    exports = []
    for filename in ("best.pt", "last.pt", "best.onnx"):
        src = checkpoint_dir / filename
        dest = models_dir / filename
        if not src.exists():
            # A stale export from a previously promoted version (e.g. best.onnx) would
            # otherwise silently point at the wrong model once best.pt is overwritten.
            if dest.exists():
                dest.unlink()
                logger.info("Removed stale %s (no %s in this checkpoint)", dest, filename)
            continue
        shutil.copy2(src, dest)
        exports.append(str(dest))
        logger.info("Copied %s -> %s", src, dest)
    return exports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    round_group = parser.add_mutually_exclusive_group(required=True)
    round_group.add_argument("--round", type=int, default=None)
    round_group.add_argument(
        "--version", type=str, default=None, help="e.g. v3 -- for a non-round build."
    )
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--status", choices=["provisional", "final"], default="provisional")
    parser.add_argument("--notes", type=str, required=True)
    parser.add_argument(
        "--dataset-info", type=Path, default=Path("data/metadata/dataset_info.json")
    )
    parser.add_argument(
        "--processed-dir",
        type=str,
        default="data/processed",
        help="Where this version's split lives, for the metadata.json location field.",
    )
    parser.add_argument(
        "--skip-openvino-export",
        action="store_true",
        help="Skip regenerating ml/models/best_openvino_model/ (~90s) -- for fast dev/test promotions.",
    )
    args = parser.parse_args()

    setup_logging()
    cfg = load_config("evaluation")
    round_name = f"round{args.round}" if args.round is not None else args.version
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
    if not args.skip_openvino_export:
        inference_cfg = load_config("inference")
        exports.append(export_openvino(models_dir, inference_cfg["img_size"]))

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
        processed_dir=args.processed_dir,
    )
    out_path = write_metadata(metadata, experiment_results_dir, round_name)
    logger.info(
        "Promoted %s (status=%s) -> %s; metadata at %s",
        round_name, args.status, models_dir / "best.pt", out_path,
    )


if __name__ == "__main__":
    main()
