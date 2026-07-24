# Phase 7 — Testing

**Spec sections used:** spec §14 NFRs (drives performance targets).
**Depends on:** Phases 4-6 (inference pipeline, REST API, Angular dashboard), the
provisional Round 1 model in `ml/models/`.

## Scope

Four categories, per the skill's Phase 7 gate, all camera-less (no physical mobile
IP-Webcam in this dev environment — the same substitution pattern used throughout
Phases 5-6: `process_frame`/`InferenceWorker` exercised directly or through a fake
`cv2.VideoCapture`, never a real camera):

1. **Functional** (`tests/end_to_end/test_functional.py`) — every FR-1-FR-10 behavior
   through the real running FastAPI app: health, status (no-camera default), a full
   violation cycle visible end to end (`/api/events` → `/api/events/{id}` →
   `/api/events/{id}/snapshot`), FR-5 duplicate suppression, FR-6 grace-period reset
   producing a second event, and CORS. The Angular Karma suite (`ui-services/angular`,
   already 11 tests from Phase 6) is this category's UI half — not duplicated here.
2. **Accuracy validation** (`ml/evaluation/deployed_accuracy.py` +
   `scripts/evaluation/validate_deployed_accuracy.py` +
   `tests/end_to_end/test_accuracy_validation.py`) — re-runs Phase 3's test-split
   evaluation through `ml.inference.predictor.Predictor` (the object `api-services`/the
   CLI actually load) instead of Phase 3's bare `ultralytics.YOLO.val()`, to catch
   drift between the training notebook and the deployed service. Computes precision/
   recall at the single deployed operating threshold (not mAP50 — a ranking metric
   unaffected by which code calls the model, already covered by Phase 3). Writes
   `docs/reports/accuracy_validation_round<N>.md`.
3. **Performance** (`tests/performance/test_latency.py`) — measures `Predictor.predict`
   latency/FPS over real test-split images, asserts the hardware-agnostic <1s
   end-to-end budget (spec §14), and writes `docs/reports/performance_round<N>.md`. The
   PRD's 15-20/10-15 FPS GPU/CPU targets are *reported, not asserted* — this dev machine
   has no dedicated GPU and isn't the Phase 8 target hardware, the same caveat pattern
   already carried for `webcam`/`stream` verification since Phase 4.
4. **Stress** (`tests/performance/test_stress.py`) — long-running stream stability
   (many frames through `process_frame` without state drift), camera-disconnect/
   reconnect recovery (`InferenceWorker` against a fake flaky `cv2.VideoCapture`), and
   concurrent `/api/status`-style reads racing a writer thread against `LiveState`'s
   lock.
5. **`configs/testing.yaml`** — round-independent budgets (latency, sample sizes,
   stress frame/client counts) read by the above, matching the config-driven convention
   used by every other phase.

## Explicitly out of scope

- Load/throughput testing against a real running `uvicorn` process over HTTP (the
  latency measurement targets the model forward pass directly, which is the dominant
  cost — no server round-trip harness was built for this POC).
- Multi-camera stress (out of scope per spec §3, same as Phase 5).
- FPS pass/fail gating on this dev machine's CPU — reported, re-measured on Phase 8
  target hardware.

## Gate → Phase 8

All four categories run with results in `docs/reports/`; failures fixed or explicitly
accepted. All new/updated tests pass (`uv run pytest`, `ng test`).
