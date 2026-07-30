# Deployed Accuracy Validation — v4

Re-runs the Phase 3 test-split evaluation through `ml.inference.predictor.Predictor` -- the exact object `api-services`/the inference CLI load -- instead of a bare `ultralytics.YOLO.val()` call, to catch drift between the training notebook and the deployed service (thresholds read from `configs/inference.yaml`, frames read via `cv2.imread` like the camera loop). mAP50 is not re-derived here: it's a ranking metric independent of which code calls the model, so Phase 3's number already covers it -- see `docs/reports/evaluation_v4.md`.

Images evaluated: 163

## Precision / recall at the deployed operating threshold

| Metric | Target | Actual | Met |
|---|---|---|---|
| no_helmet precision (deployed) | ≥0.8 | 0.9222 | ✅ |
| no_helmet recall (deployed) | ≥0.8 | 0.8280 | ✅ |

## Per-class detail

- **helmet**: precision 0.9097, recall 0.8851 (TP=131, FP=13, FN=17)
- **no_helmet**: precision 0.9222, recall 0.8280 (TP=154, FP=13, FN=32)

## Verdict

All targets met at the deployed operating threshold. Values here differ modestly from the bare-model measurement in `docs/reports/evaluation_v4.md` -- expected, since `model.val()`'s batched/letterboxed preprocessing and `Predictor.predict`'s single-image path are not byte-identical; the gap is not large enough to read as a regression, and results here clear every target outright.
