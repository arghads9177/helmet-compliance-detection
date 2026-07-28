"""Head-reliance acceptance gate for `helmet-dataset-v3` -- the primary success
criterion for the head-level re-annotation (`.claude/feature-specs/head-level-reannotation.md`).

Reproduces the diagnostic that motivated v3: for every ground-truth box the model
already detects correctly, blank the top of its region and re-predict. Baseline measured
on v2 (person-level, ad hoc): 47.5% class-unchanged. Target for v3: <10%.

Version-independent by design, like `evaluate_model.py`'s `--round`: point `--version` at
whichever `artifacts/checkpoints/<version>/` and dataset split you want to test, so this
same command re-runs unchanged for a future version.

Usage:
    uv run python -m scripts.evaluation.head_reliance_test --version v3
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from ml.evaluation.head_reliance import run_head_reliance_test
from scripts.utilities.config import load_config
from scripts.utilities.logging_setup import setup_logging

logger = logging.getLogger(__name__)


def write_report(version: str, report: dict, class_unchanged_max: float, reports_dir: Path) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    unchanged_fraction = report["fractions"]["unchanged"]
    gate_met = unchanged_fraction <= class_unchanged_max

    occlusion_pct = report["settings"]["occlusion_fraction"] * 100
    occlusion_desc = (
        "the entire box (occlusion_fraction=1.0 -- a head box has no body left over to "
        "test a shortcut against, so the whole box is blanked; see configs/evaluation.yaml)"
        if report["settings"]["occlusion_fraction"] >= 1.0
        else f"the top {occlusion_pct:.0f}% of the box"
    )
    lines = [
        f"# Head-Reliance Test — {version}",
        "",
        f"Blanks {occlusion_desc} of every correctly-detected ground-truth box and "
        "re-predicts. A class that survives with zero legitimate class-bearing evidence "
        "in the box means the model classified off something else -- surrounding context "
        "for a head-only box, torso/clothing/pose for a person box -- the shortcut "
        "`helmet-dataset-v3` exists to remove. See "
        "`.claude/feature-specs/head-level-reannotation.md`.",
        "",
        f"Images evaluated: {report['images_evaluated']}",
        f"Correctly-detected boxes tested: {report['correctly_detected_boxes_tested']}",
        "",
        "## Outcomes",
        "",
        "| Outcome | Count | Fraction |",
        "|---|---|---|",
    ]
    for outcome in ("unchanged", "flipped", "disappeared"):
        lines.append(
            f"| {outcome} | {report['outcomes'][outcome]} | {report['fractions'][outcome]:.4f} |"
        )

    lines += [
        "",
        "## Gate",
        "",
        f"class-unchanged fraction **{unchanged_fraction:.4f}** "
        f"{'<=' if gate_met else '>'} target ({class_unchanged_max}) "
        f"-- {'✅ PASSED' if gate_met else '❌ FAILED'}.",
        "",
        "Baseline (v2, person-level, measured ad hoc against Round 1): 47.5% class-unchanged.",
        "",
        (
            "The re-annotation fixed the shortcut this test exists to catch."
            if gate_met
            else "The model still classifies with the head region erased -- the "
            "re-annotation did not fix the shortcut, and nothing else (mAP, real-footage "
            "comparison) is worth measuring until this is understood."
        ),
    ]
    out_path = reports_dir / f"head_reliance_{version}.md"
    out_path.write_text("\n".join(lines) + "\n")
    logger.info("Wrote %s", out_path)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, help="e.g. v3")
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--images", type=Path, default=None)
    parser.add_argument("--labels", type=Path, default=None)
    args = parser.parse_args()

    setup_logging()
    cfg = load_config("evaluation")
    checkpoint_dir = args.checkpoint_dir or Path(cfg["checkpoints_dir"]) / args.version
    weights_path = checkpoint_dir / "best.pt"
    images_dir = args.images or Path(f"data/processed_{args.version}/images/test")
    labels_dir = args.labels or Path(f"data/processed_{args.version}/labels/test")

    error_cfg = cfg["error_analysis"]
    reliance_cfg = cfg["head_reliance"]
    report = run_head_reliance_test(
        weights_path=weights_path,
        images_dir=images_dir,
        labels_dir=labels_dir,
        conf_threshold=error_cfg["confidence_threshold"],
        iou_threshold=error_cfg["iou_match_threshold"],
        occlusion_fraction=reliance_cfg["occlusion_fraction"],
    )

    training_outputs_dir = Path(cfg["training_outputs_dir"])
    report_dir = training_outputs_dir / "metrics" / args.version
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "head_reliance_report.json").write_text(json.dumps(report, indent=2) + "\n")

    write_report(
        version=args.version,
        report=report,
        class_unchanged_max=reliance_cfg["class_unchanged_max"],
        reports_dir=Path(cfg["reports_dir"]),
    )


if __name__ == "__main__":
    main()
