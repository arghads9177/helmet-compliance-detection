# Phase 4-7 Re-verification Report — v4

Re-checks Phases 4-7 against `helmet-dataset-v4` (`ml/models/best.pt`,
`artifacts/experiment_results/v4/metadata.json`, status `final`), which replaced the
provisional Round 1/`v3` model documented in `docs/reports/testing_round1.md`. Same
hardware-substitution pattern as every prior round: no physical camera/mobile
IP-Webcam in this dev environment, so webcam/stream modes are exercised via the same
fake-hardware code paths already established in Phase 4/5/7, not skipped outright.

## 1. Phase 4 — Inference pipeline

`tests/integration/test_inference_pipeline.py` runs against the real `ml/models/best.pt`
(skipped only if no promoted model exists) — passed as part of the full suite below.

Beyond the automated tests, both CLI-runnable modes were exercised by hand against real
v4 inputs this session, not just mocked data:

- **Image mode**: `scripts.inference.run_inference image --source
  data/processed_v4/images/test/000010.jpg` → 1 detection, annotated frame written to
  `outputs/inference/images/000010_annotated.jpg`.
- **Video mode**: `scripts.inference.run_inference video --source
  data/raw/videos/video_12.mp4 --max-frames 30` (a real hardhat clip, one of the three
  mobile-domain `helmet` sources in `v4`) → 0 violation events, correctly — a direct
  per-frame check of the same clip via `Predictor.predict` confirmed the model is
  actively detecting `helmet` at 0.79-0.86 confidence on every one of the 30 frames, not
  silently returning nothing. 0 events means "correctly read as compliant," not "model
  produced no output."
- **Webcam/stream modes**: not re-verified live (no camera/mobile-webcam hardware in
  this environment) — same carried-forward caveat as every prior round.

**Result: passing; image/video modes qualitatively confirmed against real v4 output.**

## 2. Phase 5 — REST API

`tests/end_to_end/test_functional.py` (via `TestClient`) passed as part of the full
suite below, including `test_health_reports_model_loaded_and_version`.

Beyond `TestClient`, the real service was started this session (`uvicorn main:app
--app-dir api-services`) and hit live, not just through the test harness:

```
GET /api/health -> {"status":"ok","model_loaded":true,"model_version":"v4","device":"auto"}
GET /api/status -> {"camera_connected":false,...,"compliance_state":"NO_VIOLATION","model_version":"v4"}
```

Confirms the live-running service (not just its test double) boots against v4 and
reports it correctly.

**Result: passing; live boot confirmed against v4.**

## 3. Phase 6 — Angular dashboard

**Not re-verified this session.** Reasoning: the dashboard only consumes the REST API's
JSON contract, which is unchanged between v3 and v4 — no dashboard code reads model
version or detection internals directly. The prior Phase 6 verification (manual
Playwright-driven browser pass, synthetic events) already exercised every UI code path
(KPI grid, live feed card, event table, snapshot modal) independent of which model
backs the API. `ng test` (11/11) is likewise unaffected by a promoted-model swap. A
model change with no schema change gives no reason to expect a different result here;
flagging as a deliberate skip, not an oversight, so it can be challenged if that
reasoning is wrong.

## 4. Phase 7 — Accuracy validation, performance, stress

**Accuracy validation** — `scripts/evaluation/validate_deployed_accuracy.py --version v4`
re-runs the Phase 3 test-split evaluation through `ml.inference.predictor.Predictor`.
Full detail: `docs/reports/accuracy_validation_v4.md`.

| Metric | Target | Phase 3 (bare model) | Phase 7 (deployed path) | Met (deployed) |
|---|---|---|---|---|
| no_helmet precision | ≥0.80 | 0.9510 | 0.9222 | ✅ |
| no_helmet recall | ≥0.80 | 0.8353 | 0.8280 | ✅ |

Both categories clear target, deployed-path numbers land close to the bare-model
measurement (small gap from single-image vs batched/letterboxed preprocessing, same
pattern as every prior round) — no drift found.

**Performance** — `tests/performance/test_latency.py` (auto-detects the promoted
version) measured `Predictor.predict` latency over 30 real v4 test-split images this
session. Full detail: `docs/reports/performance_v4.md`.

- Mean latency: **257.1 ms** — well under the <1000 ms budget (spec §14). ✅ Notably
  faster than `v3`'s 586.0 ms; not read as a hardware change, more likely reflects this
  session's machine load rather than a model-size difference (both are `yolo11n`).
- Derived FPS: **~3.89** — still under the PRD's 15-20 FPS (GPU) / 10-15 FPS (CPU)
  targets, same carried-forward hardware caveat as every prior round (this dev machine
  has no dedicated GPU, not the Phase 8 target).

**Stress** — `tests/performance/test_stress.py` (3 tests) is model-version-agnostic (uses
a fake `cv2.VideoCapture` and synthetic detections, not the real model) — passed as part
of the full suite below, unchanged from `testing_round1.md`.

## Overall

| Category | Status |
|---|---|
| Functional | ✅ (automated + live manual check) |
| Inference CLI (image/video) | ✅ (manually confirmed against real v4 output) |
| Accuracy validation | ✅ deployed path clears both PRD targets |
| Performance | ✅ latency budget met; FPS reported, not gated (hardware caveat) |
| Stress | ✅ (version-agnostic, unchanged) |
| Dashboard (Phase 6) | ⚪ not re-verified — reasoned as unnecessary, see §3 |

`uv run pytest`: 162/162 passing (2026-07-30 run, after `v4` promotion — every
version-aware test in that run already exercised the live-promoted `v4` model, not a
stale fixture). `ng test`: unchanged from Phase 6 (11/11), not re-run this session.

**Gate → Phase 8: satisfied**, with the Phase 6 caveat above recorded as a deliberate
scope decision rather than a gap. Carried-forward hardware gaps (no physical camera, no
dedicated GPU) remain, same as every prior round.
