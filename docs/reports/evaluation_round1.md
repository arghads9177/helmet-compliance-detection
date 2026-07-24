# Evaluation Report — round1

Test-split metrics from `artifacts/checkpoints/round1/test_metrics.json`, checked against the PRD §2 numeric targets, with error analysis over the same test split.

## Metrics vs targets

| Metric | Target | Actual | Met |
|---|---|---|---|
| mAP50 (overall) | ≥0.75 | 0.8929 | ✅ |
| no_helmet precision | ≥0.8 | 0.9113 | ✅ |
| no_helmet recall | ≥0.8 | 0.7905 | ❌ |

mAP50-95: **0.6920**

## Error analysis (test split)

- Images evaluated: 65
- Images with at least one failure: 34
- True positives: 200
- Misclassifications (right box, wrong class): 10
- False positives: 33
- False negatives (missed detections): 34

Worst-offender images and annotated failure crops (red=FP, orange=FN, yellow=wrong-class) are in `outputs/training/metrics/round1/failures`; full per-image list in `outputs/training/metrics/round1/error_analysis_report.json`.

Confusion matrix: `outputs/training/confusion_matrix/round1`. PR/P/R/F1 curves: `outputs/training/PR_curve/round1`. Loss curves (`results.csv`): `outputs/training/loss_curves/round1`.

## Verdict

Not all targets met on this round — see `docs/implementation-plan.md` Phase 2/3 sections for whether this is accepted as a known, carried-forward gap (e.g. Round 1 pipeline-validation) or a real regression to fix.
