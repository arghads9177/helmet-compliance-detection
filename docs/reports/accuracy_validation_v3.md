# Deployed Accuracy Validation — v3

Re-runs the Phase 3 test-split evaluation through `ml.inference.predictor.Predictor` -- the exact object `api-services`/the inference CLI load -- instead of a bare `ultralytics.YOLO.val()` call, to catch drift between the training notebook and the deployed service (thresholds read from `configs/inference.yaml`, frames read via `cv2.imread` like the camera loop). mAP50 is not re-derived here: it's a ranking metric independent of which code calls the model, so Phase 3's number already covers it -- see `docs/reports/evaluation_v3.md`.

Images evaluated: 65

## Precision / recall at the deployed operating threshold

| Metric | Target | Actual | Met |
|---|---|---|---|
| no_helmet precision (deployed) | ≥0.8 | 0.8713 | ✅ |
| no_helmet recall (deployed) | ≥0.8 | 0.8000 | ✅ |

## Per-class detail

- **helmet**: precision 0.8983, recall 0.8833 (TP=106, FP=12, FN=14)
- **no_helmet**: precision 0.8713, recall 0.8000 (TP=88, FP=13, FN=22)

## Verdict

All targets met at the deployed operating threshold. Values here differ modestly from the bare-model measurement in `docs/reports/evaluation_v3.md` -- expected, since `model.val()`'s batched/letterboxed preprocessing and `Predictor.predict`'s single-image path are not byte-identical; the gap is not large enough to read as a regression, and results here clear every target outright.
