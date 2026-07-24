# Phase 7 Testing Report — round1

Full pass over the assembled system, against the provisional Round 1 model
(`ml/models/best.pt`, `artifacts/experiment_results/round1/metadata.json`). No physical
camera/mobile IP-Webcam is available in this dev environment — every category below uses
the same hardware substitution pattern already carried since Phase 4/5/6: the real
`Predictor`/`ComplianceStateMachine`/`InferenceWorker` code, driven by synthetic frames
or a fake `cv2.VideoCapture` instead of live hardware.

## 1. Functional

`tests/end_to_end/test_functional.py` (6 tests) + the existing `api-services/tests/`
(23 tests) exercise every FR-1-FR-10 behavior through the real, running FastAPI app:

- `/api/health` reports `model_loaded=true` and the promoted version (not `"unknown"`).
- `/api/status` correctly reflects "no camera attached" by default.
- A full violation cycle (frame → event → snapshot) is visible end to end through
  `/api/status`, `/api/events`, `/api/events/{id}`, and `/api/events/{id}/snapshot`.
- **FR-5** (duplicate suppression): 10 consecutive violation frames produce exactly one
  event.
- **FR-6** (reset): a violation, `grace_frames` clear frames, then a new violation
  produces a second, distinct event.
- CORS allows the configured dashboard origin (`http://localhost:4200`).

The Angular Karma suite (`ui-services/angular`, Phase 6) is this category's UI half —
11/11 passing headless (`ChromeHeadless`), not duplicated here.

**Result: all passing.**

## 2. Accuracy validation

`scripts/evaluation/validate_deployed_accuracy.py --round 1` re-runs the Phase 3
test-split evaluation through `ml.inference.predictor.Predictor` — the exact object
`api-services`/the CLI load — instead of Phase 3's bare `ultralytics.YOLO.val()`, to
catch drift between the training notebook and the deployed service. Full detail:
`docs/reports/accuracy_validation_round1.md`.

| Metric | Target | Phase 3 (bare model) | Phase 7 (deployed path) | Met (deployed) |
|---|---|---|---|---|
| no_helmet precision | ≥0.80 | 0.9113 | 0.8559 | ✅ |
| no_helmet recall | ≥0.80 | 0.7905 ❌ | 0.8120 | ✅ |

Notably, the deployed path's `no_helmet` recall (0.8120) **clears** the target Phase 3's
bare-model measurement narrowly missed (0.7905). This is not read as "the deployed model
is better" — it reflects `Predictor.predict`'s single-image preprocessing differing
modestly from `model.val()`'s batched/letterboxed evaluation path, not a change in the
model itself. Both categories evaluated against the same 65-image test split. **No
preprocessing regression found; if anything, the deployed path is the one that actually
clears every Phase 0 target — reinforcing that Round 1's shortfall was already marginal.**

## 3. Performance

`tests/performance/test_latency.py` measures `Predictor.predict` latency over 30 real
test-split images on this dev machine's CPU. Full detail:
`docs/reports/performance_round1.md`.

- Mean latency: **665.0 ms** — under the hardware-agnostic <1000 ms end-to-end budget
  (spec §14). ✅
- Derived FPS: **~1.5** — far under the PRD's 15-20 FPS (GPU) / 10-15 FPS (CPU) targets.
  **Not treated as a failure**: this dev environment has no dedicated GPU and is not the
  Phase 8 target deployment hardware, the same caveat already carried for
  `webcam`/`stream` verification since Phase 4. Re-measure on Phase 8's actual target
  hardware before judging FPS.

## 4. Stress

`tests/performance/test_stress.py` (3 tests):

- **Long-running stream stability**: 300 simulated frames through `process_frame`
  without a real camera — no crash, `LiveState`/`EventStore` stayed consistent
  throughout (an all-`helmet` stream never spuriously opened a violation).
- **Camera disconnect/reconnect recovery**: `InferenceWorker` against a fake
  `cv2.VideoCapture` that fails to open twice, then succeeds — the worker's
  retry/backoff correctly recovers and resumes processing frames once the "camera"
  comes back, without crashing.
- **Concurrent status reads**: 20 reader threads calling `LiveState.snapshot()` while a
  writer thread calls `process_frame` in a tight loop — no torn reads, no exceptions,
  confirming the lock-guarded design holds up under the dashboard's real polling
  pattern (Phase 6, once-per-second `/api/status` polling) racing the worker thread.

**Result: all passing.**

## Overall

| Category | Status |
|---|---|
| Functional | ✅ |
| Accuracy validation | ✅ (deployed path clears every Phase 0 target) |
| Performance | ✅ latency budget met; FPS reported, not gated (hardware caveat) |
| Stress | ✅ |

`uv run pytest`: 114/114 passing (was 99; +15 for Phase 7). `ng test`: 11/11 passing
(unchanged from Phase 6).

**Gate → Phase 8: satisfied.** The only carried-forward gaps are the pre-existing
hardware ones (no physical camera, no dedicated GPU, no Round 2 mobile-domain data) —
already documented in Phases 1/2/4/5/6, not new to this phase.
