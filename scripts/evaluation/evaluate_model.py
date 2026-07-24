"""Phase 3 evaluation for one training round: check the round's test-split metrics
against the PRD §2 targets, reproduce the confusion matrix / PR curve locally (the Colab
notebook doesn't always bring plots back), run error analysis on the test split, and
write a human-readable report to `docs/reports/`.

Round-independent: everything here is driven by `--round`, which selects
`artifacts/checkpoints/round<N>/` and the corresponding `data/processed/` test split (the
same split object for both rounds; Round 2 just has a differently-trained model behind
it). Round 2 evaluation is this same command with `--round 2` -- no code changes.

Usage:
    uv run python -m scripts.evaluation.evaluate_model --round 1
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

from ml.evaluation.error_analysis import run_error_analysis
from ml.evaluation.targets import check_targets
from scripts.utilities.config import load_config
from scripts.utilities.logging_setup import setup_logging

logger = logging.getLogger(__name__)


CONFUSION_MATRIX_PLOTS = ("confusion_matrix.png", "confusion_matrix_normalized.png")
PR_CURVE_PLOTS = ("PR_curve.png", "P_curve.png", "R_curve.png", "F1_curve.png")


def reproduce_plots(
    weights_path: Path, dataset_yaml: Path, checkpoint_dir: Path,
    training_outputs_dir: Path, round_name: str,
) -> dict[str, Path]:
    """Re-run model.val(split='test', plots=True) locally against the promoted weights to
    get the confusion matrix / PR curve plots Ultralytics only saves into its own run
    directory (not part of the Colab checkpoint download), and copy the training-run
    `results.csv` loss curve alongside them. Uses the same weights and same test split as
    the notebook's own `test_metrics.json`, so this is a reproduction check, not a
    re-measurement -- numbers should match; a visible mismatch is worth investigating."""
    from ultralytics import YOLO

    confusion_matrix_dir = training_outputs_dir / "confusion_matrix" / round_name
    pr_curve_dir = training_outputs_dir / "PR_curve" / round_name
    loss_curves_dir = training_outputs_dir / "loss_curves" / round_name
    for d in (confusion_matrix_dir, pr_curve_dir, loss_curves_dir):
        d.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(weights_path))
    results = model.val(data=str(dataset_yaml), split="test", plots=True, verbose=False)
    run_dir = Path(results.save_dir)

    for name in CONFUSION_MATRIX_PLOTS:
        src = run_dir / name
        if src.exists():
            shutil.copy2(src, confusion_matrix_dir / name)
    for name in PR_CURVE_PLOTS:
        src = run_dir / name
        if src.exists():
            shutil.copy2(src, pr_curve_dir / name)

    results_csv = checkpoint_dir / "results.csv"
    if results_csv.exists():
        shutil.copy2(results_csv, loss_curves_dir / "results.csv")

    return {"confusion_matrix": confusion_matrix_dir, "pr_curve": pr_curve_dir, "loss_curves": loss_curves_dir}


def write_report(
    round_name: str,
    test_metrics: dict,
    targets_report,
    error_report: dict,
    plot_dirs: dict[str, Path],
    error_output_dir: Path,
    reports_dir: Path,
) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Evaluation Report — {round_name}",
        "",
        f"Test-split metrics from `artifacts/checkpoints/{round_name}/test_metrics.json`, "
        "checked against the PRD §2 numeric targets, with error analysis over the same "
        "test split.",
        "",
        "## Metrics vs targets",
        "",
        "| Metric | Target | Actual | Met |",
        "|---|---|---|---|",
    ]
    for check in targets_report.checks:
        lines.append(f"| {check.name} | ≥{check.target} | {check.actual:.4f} | {'✅' if check.met else '❌'} |")

    lines += [
        "",
        f"mAP50-95: **{test_metrics['mAP50_95']:.4f}**",
        "",
        "## Error analysis (test split)",
        "",
        f"- Images evaluated: {error_report['images_evaluated']}",
        f"- Images with at least one failure: {error_report['images_with_failures']}",
        f"- True positives: {error_report['totals']['true_positives']}",
        f"- Misclassifications (right box, wrong class): {error_report['totals']['misclassifications']}",
        f"- False positives: {error_report['totals']['false_positives']}",
        f"- False negatives (missed detections): {error_report['totals']['false_negatives']}",
        "",
        "Worst-offender images and annotated failure crops (red=FP, orange=FN, "
        "yellow=wrong-class) are in "
        f"`{error_output_dir / 'failures'}`; full per-image list in "
        f"`{error_output_dir / 'error_analysis_report.json'}`.",
        "",
        f"Confusion matrix: `{plot_dirs['confusion_matrix']}`. "
        f"PR/P/R/F1 curves: `{plot_dirs['pr_curve']}`. "
        f"Loss curves (`results.csv`): `{plot_dirs['loss_curves']}`.",
        "",
        "## Verdict",
        "",
        (
            "All targets met on this round."
            if targets_report.all_met
            else "Not all targets met on this round — see `docs/implementation-plan.md` "
            "Phase 2/3 sections for whether this is accepted as a known, carried-forward "
            "gap (e.g. Round 1 pipeline-validation) or a real regression to fix."
        ),
    ]
    out_path = reports_dir / f"evaluation_{round_name}.md"
    out_path.write_text("\n".join(lines) + "\n")
    logger.info("Wrote %s", out_path)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--dataset-yaml", type=Path, default=Path("data/processed/dataset.yaml"))
    parser.add_argument("--images", type=Path, default=Path("data/processed/images/test"))
    parser.add_argument("--labels", type=Path, default=Path("data/processed/labels/test"))
    args = parser.parse_args()

    setup_logging()
    cfg = load_config("evaluation")
    round_name = f"round{args.round}"
    checkpoint_dir = args.checkpoint_dir or Path(cfg["checkpoints_dir"]) / round_name
    weights_path = checkpoint_dir / "best.pt"

    test_metrics = json.loads((checkpoint_dir / "test_metrics.json").read_text())
    targets_report = check_targets(test_metrics, cfg["targets"])
    for check in targets_report.checks:
        logger.info("%-25s target=%.2f actual=%.4f met=%s", check.name, check.target, check.actual, check.met)

    training_outputs_dir = Path(cfg["training_outputs_dir"])
    plot_dirs = reproduce_plots(weights_path, args.dataset_yaml, checkpoint_dir, training_outputs_dir, round_name)

    error_cfg = cfg["error_analysis"]
    error_output_dir = training_outputs_dir / "metrics" / round_name
    error_report = run_error_analysis(
        weights_path=weights_path,
        images_dir=args.images,
        labels_dir=args.labels,
        output_dir=error_output_dir,
        conf_threshold=error_cfg["confidence_threshold"],
        iou_threshold=error_cfg["iou_match_threshold"],
        worst_offenders_count=error_cfg["worst_offenders_count"],
    )

    write_report(
        round_name=round_name,
        test_metrics=test_metrics,
        targets_report=targets_report,
        error_report=error_report,
        plot_dirs=plot_dirs,
        error_output_dir=error_output_dir,
        reports_dir=Path(cfg["reports_dir"]),
    )


if __name__ == "__main__":
    main()
